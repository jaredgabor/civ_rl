"""Gymnasium boundary for canonical and fixed-family placement siege."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from engine.game import Game
from engine.scenarios import InitialSiegeScenario, ScenarioSpec
from engine.types import Outcome
from rl.actions import ACTION_COUNT, action_mask, decode_action, normalize_action_id
from rl.config import MAX_LEGAL_ACTIONS, AgentConfig, contract_versions, validate_seed
from rl.environment_spec import EnvironmentSpec, PlacementSuite
from rl.observation import OBSERVATION_SIZE, encode_observation, validate_scenario
from rl.placements import Placement
from rl.rewards import transition_reward


class CivSiegeEnv(gym.Env[np.ndarray, int]):
    """One step is one action for any unit, or a global EndTurn."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(
        self,
        *,
        scenario: ScenarioSpec | None = None,
        environment: EnvironmentSpec = EnvironmentSpec(),
        suite: PlacementSuite | None = None,
        config: AgentConfig = AgentConfig(),
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if scenario is not None and environment.mode != "canonical":
            raise ValueError("scenario and placement environment are ambiguous")
        scenario = InitialSiegeScenario() if scenario is None else scenario
        validate_scenario(scenario)
        if (environment.mode == "canonical") != (suite is None):
            raise ValueError("placement modes require exactly one suite source")
        if suite is not None and suite.digest != environment.suite_digest:
            raise ValueError("suite digest differs from environment specification")
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        self.config = config
        self.environment = environment
        self.suite = suite
        self.render_mode = render_mode
        self.game = Game(scenario)
        self.action_space = spaces.Discrete(ACTION_COUNT)
        self.observation_space = spaces.Box(0.0, 1.0, (OBSERVATION_SIZE,), np.float32)
        self._ready = False
        self._renderer = None
        self._last_action = None
        self._last_events = ()
        self._layout: Placement | None = None
        self._layout_rng: np.random.Generator | None = None
        self._engine_rng: np.random.Generator | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            validate_seed(seed)
        if self.environment.mode == "fixed":
            if type(options) is not dict or not {"layout_id"} <= set(options) <= {
                "layout_id",
                "engine_seed",
            }:
                raise ValueError("fixed placement reset requires layout_id")
            layout = self.suite.find(options["layout_id"], self.environment.split)
            if "engine_seed" in options:
                validate_seed(options["engine_seed"])
        elif options:
            raise ValueError("this environment mode has no reset options")
        else:
            layout = None
        super().reset(seed=seed)
        if self.environment.mode == "canonical":
            engine_seed = (
                seed if seed is not None else int(self.np_random.integers(0, 2**32))
            )
        else:
            if seed is not None or self._layout_rng is None:
                root_seed = (
                    seed if seed is not None else int(self.np_random.integers(0, 2**32))
                )
                layout_child, engine_child = np.random.SeedSequence(root_seed).spawn(2)
                self._layout_rng = np.random.default_rng(layout_child)
                self._engine_rng = np.random.default_rng(engine_child)
            if self.environment.mode == "train_pool":
                if self._layout_rng.random() < self.environment.canonical_probability:
                    layout = None
                else:
                    pool = self.suite.for_split("train")
                    layout = pool[int(self._layout_rng.integers(len(pool)))]
            engine_seed = (
                options["engine_seed"]
                if self.environment.mode == "fixed" and "engine_seed" in options
                else int(self._engine_rng.integers(0, 2**32))
            )
        self._layout = layout
        selected = InitialSiegeScenario() if layout is None else layout.scenario()
        self.game = Game(selected, seed=engine_seed)
        self._ready = True
        self._last_action, self._last_events = None, ()
        self._renderer = None
        return encode_observation(self.game.snapshot(), 0), self._info()

    def _require_reset(self) -> None:
        if not self._ready:
            raise RuntimeError("reset the environment before using it")

    def _info(
        self,
        *,
        action_id=None,
        invalid_action=False,
        task_reward=0.0,
        shaping_reward=0.0,
        outcome_score=None,
        reward_compensation=None,
    ) -> dict:
        outcome = self.game.state.outcome
        snapshot = self.game.snapshot()
        return {
            "engine_seed": self.game.seed,
            "environment_spec_version": self.environment.version,
            "layout_id": "canonical"
            if self._layout is None
            else self._layout.layout_id,
            "suite_digest": self.environment.suite_digest,
            "split": "canonical" if self._layout is None else self._layout.split,
            "distance_stratum": None
            if self._layout is None
            else self._layout.distance_stratum,
            "scenario": self.game.scenario.name,
            "scenario_version": self.game.scenario.version,
            "contract_versions": contract_versions(),
            "turn": self.game.state.turn,
            "action_count": len(self.game.actions),
            "action_id": action_id,
            "outcome": None if outcome is None else outcome.value,
            "is_success": outcome == Outcome.CITY_CAPTURED,
            "invalid_action": invalid_action,
            "task_reward": float(task_reward),
            "shaping_reward": float(shaping_reward),
            "outcome_score": outcome_score,
            "reward_compensation": reward_compensation,
            "events": () if invalid_action else self._last_events,
            "city_hp": snapshot.cities[0].hp,
            "city_active": snapshot.cities[0].active,
            "unit_hp": tuple(unit.hp for unit in snapshot.units),
            "alive_attackers": sum(unit.alive for unit in snapshot.units),
        }

    def action_masks(self) -> np.ndarray:
        self._require_reset()
        return action_mask(self.game)

    def step(self, action: int):
        self._require_reset()
        if self.game.state.outcome is not None:
            raise RuntimeError("episode has terminated; reset before another step")
        action_id = normalize_action_id(action)
        before = self.game.snapshot()
        if not self.action_masks()[action_id]:
            return (
                encode_observation(before, len(self.game.actions)),
                -1.0,
                False,
                False,
                self._info(action_id=action_id, invalid_action=True, task_reward=-1.0),
            )
        decoded = decode_action(action_id)
        events = self.game.apply(decoded)
        self._last_action, self._last_events = decoded, events
        after = self.game.snapshot()
        count = len(self.game.actions)
        reward = transition_reward(before, after, self.config, action_count=count)
        if len(self.game.actions) > MAX_LEGAL_ACTIONS:
            raise RuntimeError("legal episode exceeded the 140-action bound")
        return (
            encode_observation(after, count),
            reward.total,
            after.outcome is not None,
            False,
            self._info(
                action_id=action_id,
                task_reward=reward.task,
                shaping_reward=reward.shaping,
                outcome_score=reward.outcome_score,
                reward_compensation=reward.compensation,
            ),
        )

    def render(self):
        self._require_reset()
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from render.debug_renderer import DebugRenderer

            self._renderer = DebugRenderer()
        return self._renderer.render_rgb_array(
            self.game.snapshot(),
            last_action=self._last_action,
            events=self._last_events,
        )

    def close(self) -> None:
        self._renderer = None
        self._ready = False
