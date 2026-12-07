"""One-sided MaskablePPO boundary around a symmetric general match."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from engine.actions import Action, EndTurn, Event
from engine.game import Game
from engine.matches import MatchSpec, opponent
from engine.types import Owner
from rl.candidates import DEFAULT_CANDIDATE_CAPACITY
from rl.match_observation import (
    build_match_decision,
    decision_observation,
    match_contract_versions,
    match_observation_space,
)
from rl.match_rewards import RewardParts, transition_reward


class MatchOpponent(Protocol):
    """Episode-frozen opponent selecting one currently legal engine action."""

    def choose_action(self, game: Game) -> Action: ...


class EndTurnOpponent:
    """Minimal legal opponent for interface integration, not a pilot baseline."""

    def choose_action(self, game: Game) -> Action:
        return EndTurn(game.state.active_owner)


def replay_match_actions(
    scenario: MatchSpec,
    seed: int,
    actions: tuple[Action, ...],
    *,
    action_limit: int = 1000,
) -> Game:
    """Reconstruct engine truth, including an environment action-limit draw."""
    if type(action_limit) is not int or action_limit <= 0:
        raise ValueError("action limit must be positive")
    game = Game(scenario, seed=seed)
    for action in actions:
        game.apply(action)
        if game.result is None and len(game.actions) >= action_limit:
            game.terminate_action_limit()
    return game


class MatchCivEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario: MatchSpec,
        *,
        learner_owner: Owner = Owner.ATTACKER,
        opponent_factory: Callable[[int], MatchOpponent] | None = None,
        action_limit: int = 1000,
        opponent_phase_limit: int = 128,
    ) -> None:
        if not isinstance(scenario, MatchSpec) or not isinstance(learner_owner, Owner):
            raise ValueError("general match and learner Owner are required")
        if type(action_limit) is not int or action_limit <= 0:
            raise ValueError("action limit must be positive")
        if type(opponent_phase_limit) is not int or opponent_phase_limit <= 0:
            raise ValueError("opponent phase limit must be positive")
        self.scenario = scenario
        self.learner_owner = learner_owner
        self.opponent_owner = opponent(learner_owner)
        self.opponent_factory = opponent_factory or (lambda seed: EndTurnOpponent())
        self.action_limit = action_limit
        self.opponent_phase_limit = opponent_phase_limit
        self.action_space = spaces.Discrete(DEFAULT_CANDIDATE_CAPACITY)
        self.observation_space = match_observation_space()
        self.game: Game | None = None
        self._opponent: MatchOpponent | None = None
        self._decision = None
        self._episode_serial = 0
        self._opening_reward = 0.0
        self._reward_totals = {owner: 0.0 for owner in Owner}

    @property
    def candidate_snapshot(self):
        if self._decision is None:
            raise ValueError("reset the match before requesting candidates")
        return self._decision

    def _identity(self) -> str:
        return f"match-{self._episode_serial}:{self.scenario.name}:{self.game.seed}"

    def _decision_observation(self) -> dict[str, np.ndarray]:
        self._decision = build_match_decision(
            self.game, episode_identity=self._identity(), perspective=self.learner_owner
        )
        return decision_observation(self._decision)

    def _terminal_observation(self) -> dict[str, np.ndarray]:
        # Terminal state truth is observable, but no further decision is legal.
        return self._decision_observation()

    def _apply(self, action: Action) -> tuple[tuple[Event, ...], RewardParts]:
        before = self.game.state.copy()
        events = self.game.apply(action)
        if self.game.result is None and len(self.game.actions) >= self.action_limit:
            events = (*events, self.game.terminate_action_limit())
        own = transition_reward(before, self.game.state, self.learner_owner)
        enemy = transition_reward(before, self.game.state, self.opponent_owner)
        self._reward_totals[self.learner_owner] += own.total
        self._reward_totals[self.opponent_owner] += enemy.total
        return events, own

    def _opponent_phase(self) -> tuple[tuple[Action, ...], tuple[Event, ...], float]:
        actions: list[Action] = []
        events: list[Event] = []
        reward = 0.0
        while (
            self.game.result is None
            and self.game.state.active_owner == self.opponent_owner
        ):
            if len(actions) >= self.opponent_phase_limit:
                raise RuntimeError("opponent did not finish its phase within the guard")
            action = self._opponent.choose_action(self.game)
            if action not in self.game.legal_actions():
                raise ValueError("opponent selected an illegal action")
            action_events, parts = self._apply(action)
            actions.append(action)
            events.extend(action_events)
            reward += parts.total
        return tuple(actions), tuple(events), reward

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options:
            raise ValueError("match reset options are not supported")
        episode_seed = int(self.np_random.integers(0, 2**31))
        self.game = Game(self.scenario, seed=episode_seed)
        self._decision = None
        self._opponent = self.opponent_factory(episode_seed)
        if not callable(getattr(self._opponent, "choose_action", None)):
            raise ValueError("opponent factory must produce a decision policy")
        self._episode_serial += 1
        self._reward_totals = {owner: 0.0 for owner in Owner}
        self._opening_reward = 0.0
        opening_actions: tuple[Action, ...] = ()
        if self.game.state.active_owner == self.opponent_owner:
            opening_actions, _, self._opening_reward = self._opponent_phase()
        if self.game.result is not None:
            raise ValueError("match ended before the learner's first decision")
        observation = self._decision_observation()
        if not self.observation_space.contains(observation):
            raise ValueError("match observation violates its declared space")
        return observation, {
            "contract_versions": match_contract_versions(),
            "opening_opponent_actions": opening_actions,
            "opening_reward_buffer": self._opening_reward,
            "decision_digest": self._decision.decision_digest,
            "engine_seed": episode_seed,
        }

    def action_masks(self) -> np.ndarray:
        if self._decision is None:
            raise ValueError("reset the match before requesting an action mask")
        mask = np.zeros(DEFAULT_CANDIDATE_CAPACITY, dtype=bool)
        if self.game.result is None:
            mask[: self._decision.candidate_count] = True
        return mask

    def step(self, action_index: int):
        if self.game is None or self._decision is None:
            raise ValueError("reset the match before acting")
        if self.game.result is not None:
            raise ValueError("match has ended")
        if (
            type(action_index) not in (int, np.int64, np.int32)
            or not 0 <= action_index < self._decision.candidate_count
        ):
            raise ValueError("learner action index is outside the legal candidate list")
        selected = self._decision.actions[action_index]
        selected_digest = self._decision.decision_digest
        selected_key = self._decision.action_keys[action_index]
        events, parts = self._apply(selected)
        opponent_actions: tuple[Action, ...] = ()
        opponent_events: tuple[Event, ...] = ()
        opponent_reward = 0.0
        if (
            self.game.result is None
            and self.game.state.active_owner == self.opponent_owner
        ):
            opponent_actions, opponent_events, opponent_reward = self._opponent_phase()
        opening_reward = self._opening_reward
        reward = opening_reward + parts.total + opponent_reward
        self._opening_reward = 0.0
        terminal = self.game.result is not None
        observation = (
            self._terminal_observation() if terminal else self._decision_observation()
        )
        info = {
            "contract_versions": match_contract_versions(),
            "selected_decision_digest": selected_digest,
            "selected_candidate_index": action_index,
            "selected_action_key": selected_key,
            "learner_action": selected,
            "learner_events": events,
            "opponent_actions": opponent_actions,
            "opponent_events": opponent_events,
            "reward_components": {
                "opening_opponent_phase": opening_reward,
                "learner_potential": parts.potential_change,
                "learner_terminal": parts.terminal_payoff,
                "opponent_phase": opponent_reward,
            },
            "episode_reward_totals": dict(self._reward_totals),
            "engine_action_count": len(self.game.actions),
            "result": self.game.result,
            "state_digest": self._decision.state_digest,
        }
        return observation, float(reward), terminal, False, info
