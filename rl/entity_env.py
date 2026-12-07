"""Gymnasium boundary for raw entity observations and candidate indices."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from engine.actions import DamageEvent, EndTurn
from engine.scripted_defender import DefenderPolicy, ScriptedDefender
from engine.types import Owner, TargetKind
from rl.candidate_env import CandidateCivSiegeEnv
from rl.candidates import ACTION_KEY_SIZE, DEFAULT_CANDIDATE_CAPACITY, DESCRIPTOR_SIZE
from rl.config import CONFIG_VERSION, REWARD_VERSION
from rl.entity_observation import (
    CITY_FEATURE_SIZE,
    ENTITY_ACTION_KEY_VERSION,
    ENTITY_CANDIDATE_ACTION_VERSION,
    ENTITY_DESCRIPTOR_VERSION,
    ENTITY_OBSERVATION_VERSION,
    ENTITY_SCHEMA_VERSION,
    ENTITY_SNAPSHOT_VERSION,
    GLOBAL_FEATURE_SIZE,
    MAX_BOARD_HEIGHT,
    MAX_BOARD_WIDTH,
    MAX_CITIES,
    MAX_CUBE_COORD,
    MAX_TILES,
    MAX_UNITS,
    OBJECTIVE_SCHEMA_VERSION,
    TILE_FEATURE_SIZE,
    TOKEN_CAPACITY,
    UNIT_FEATURE_SIZE,
    EntityCandidateSnapshot,
    build_entity_candidate_snapshot,
)


def entity_contract_versions() -> dict[str, int]:
    return {
        "config": CONFIG_VERSION,
        "observation": ENTITY_OBSERVATION_VERSION,
        "entity_schema": ENTITY_SCHEMA_VERSION,
        "objective_schema": OBJECTIVE_SCHEMA_VERSION,
        "action": ENTITY_CANDIDATE_ACTION_VERSION,
        "descriptor": ENTITY_DESCRIPTOR_VERSION,
        "action_key": ENTITY_ACTION_KEY_VERSION,
        "candidate_order": 1,
        "candidate_snapshot": ENTITY_SNAPSHOT_VERSION,
        "reward": REWARD_VERSION,
    }


def _int_box(low: int, high: int, shape: tuple[int, ...], dtype=np.int16):
    return spaces.Box(low, high, shape, dtype=dtype)


class EntityCivSiegeEnv(CandidateCivSiegeEnv):
    """Attacker decisions backed by raw, replayable entity arrays.

    A scenario with a defender automatically receives a seeded scripted
    opponent. Its complete phase is one hidden part of the attacker EndTurn
    transition, never a separate policy decision.
    """

    def __init__(
        self,
        *args,
        candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY,
        defender_policy: DefenderPolicy | None = None,
        defender_max_actions: int = 128,
        **kwargs,
    ):
        if candidate_capacity != DEFAULT_CANDIDATE_CAPACITY:
            raise ValueError("entity contract requires candidate capacity 256")
        if defender_policy is not None and not isinstance(
            defender_policy, DefenderPolicy
        ):
            raise ValueError("defender policy must be a DefenderPolicy")
        if type(defender_max_actions) is not int or defender_max_actions <= 0:
            raise ValueError("defender max actions must be a positive integer")
        kwargs.setdefault("allow_variable_scenario", True)
        super().__init__(*args, candidate_capacity=candidate_capacity, **kwargs)
        self._defender_policy = defender_policy
        self._defender_max_actions = defender_max_actions
        self._defender: ScriptedDefender | None = None
        self._last_defender_actions = ()
        self._last_defender_events = ()
        self.observation_space = spaces.Dict(
            {
                "tile_features": spaces.Box(
                    -1.0, 1.0, (MAX_TILES, TILE_FEATURE_SIZE), dtype=np.float32
                ),
                "tile_coordinates": _int_box(
                    -MAX_CUBE_COORD, MAX_CUBE_COORD, (MAX_TILES, 3)
                ),
                "tile_keys": _int_box(
                    -1, max(MAX_BOARD_HEIGHT, MAX_BOARD_WIDTH) - 1, (MAX_TILES, 2)
                ),
                "tile_mask": spaces.MultiBinary(MAX_TILES),
                "unit_features": spaces.Box(
                    -1.0, 1.0, (MAX_UNITS, UNIT_FEATURE_SIZE), dtype=np.float32
                ),
                "unit_coordinates": _int_box(
                    -MAX_CUBE_COORD, MAX_CUBE_COORD, (MAX_UNITS, 3)
                ),
                "unit_keys": _int_box(-1, MAX_UNITS - 1, (MAX_UNITS,)),
                "unit_owners": _int_box(0, 2, (MAX_UNITS,), dtype=np.int8),
                "unit_mask": spaces.MultiBinary(MAX_UNITS),
                "city_features": spaces.Box(
                    -1.0, 1.0, (MAX_CITIES, CITY_FEATURE_SIZE), dtype=np.float32
                ),
                "city_coordinates": _int_box(
                    -MAX_CUBE_COORD, MAX_CUBE_COORD, (MAX_CITIES, 3)
                ),
                "city_keys": _int_box(-1, MAX_CITIES - 1, (MAX_CITIES,)),
                "city_owners": _int_box(0, 2, (MAX_CITIES,), dtype=np.int8),
                "city_mask": spaces.MultiBinary(MAX_CITIES),
                "global_features": spaces.Box(
                    -1.0, 1.0, (GLOBAL_FEATURE_SIZE,), dtype=np.float32
                ),
                "objective_ref": _int_box(-1, TOKEN_CAPACITY - 1, (1,)),
                "candidate_features": spaces.Box(
                    -1.0, 1.0, (candidate_capacity, DESCRIPTOR_SIZE), dtype=np.float32
                ),
                "candidate_refs": _int_box(
                    -1, TOKEN_CAPACITY - 1, (candidate_capacity, 2)
                ),
                "candidate_keys": spaces.Box(
                    np.full((candidate_capacity, ACTION_KEY_SIZE), -1, dtype=np.int32),
                    np.broadcast_to(
                        np.asarray(
                            [
                                4,
                                MAX_UNITS - 1,
                                2,
                                3,
                                MAX_UNITS - 1,
                                MAX_BOARD_HEIGHT - 1,
                                MAX_BOARD_WIDTH - 1,
                            ],
                            dtype=np.int32,
                        ),
                        (candidate_capacity, ACTION_KEY_SIZE),
                    ).copy(),
                    dtype=np.int32,
                ),
                "candidate_mask": spaces.MultiBinary(candidate_capacity),
            }
        )

    @property
    def candidate_snapshot(self) -> EntityCandidateSnapshot:
        return super().candidate_snapshot  # type: ignore[return-value]

    def _episode_identity(self) -> str:
        layout_id = (
            "canonical"
            if self._layout is None
            else self._layout.layout_id
            if hasattr(self._layout, "layout_id")
            else self._layout.scenario_id
        )
        return f"entity-episode-{self._episode_serial}:{layout_id}:engine-seed-{self.game.seed}"

    def _build_candidates(self) -> EntityCandidateSnapshot:
        snapshot = build_entity_candidate_snapshot(
            self.game,
            episode_identity=self._episode_identity(),
            action_count=len(self.game.actions),
        )
        if snapshot.candidate_count > self.candidate_capacity:
            raise ValueError(
                f"legal candidate count {snapshot.candidate_count} exceeds configured capacity {self.candidate_capacity}"
            )
        return snapshot

    def _observation(self) -> dict[str, np.ndarray]:
        decision = self.candidate_snapshot
        observation = {
            name: array.copy() for name, array in decision.entities.arrays().items()
        }
        count = decision.candidate_count
        features = np.zeros(
            (self.candidate_capacity, DESCRIPTOR_SIZE), dtype=np.float32
        )
        references = np.full((self.candidate_capacity, 2), -1, dtype=np.int16)
        keys = np.full((self.candidate_capacity, ACTION_KEY_SIZE), -1, dtype=np.int32)
        mask = np.zeros(self.candidate_capacity, dtype=np.int8)
        features[:count] = decision.descriptors
        references[:count] = decision.references
        keys[:count] = decision.key_array
        mask[:count] = 1
        observation.update(
            candidate_features=features,
            candidate_refs=references,
            candidate_keys=keys,
            candidate_mask=mask,
        )
        return observation

    def _candidate_info(
        self,
        info: dict[str, Any],
        *,
        decision: EntityCandidateSnapshot | None = None,
        selected_index: int | None = None,
        selected_key: tuple[int, ...] | None = None,
    ) -> dict[str, Any]:
        current = self.candidate_snapshot
        result = dict(info)
        result.update(
            contract_versions=entity_contract_versions(),
            candidate_capacity=self.candidate_capacity,
            candidate_count=current.candidate_count,
            decision_digest=current.decision_digest,
            entity_state_digest=current.state_digest,
            descriptor_version=ENTITY_DESCRIPTOR_VERSION,
            action_key_version=ENTITY_ACTION_KEY_VERSION,
            candidate_order_version=current.order_version,
            selected_candidate_index=selected_index,
            selected_action_key=selected_key,
            selected_candidate_count=None
            if decision is None
            else decision.candidate_count,
            selected_decision_digest=None
            if decision is None
            else decision.decision_digest,
        )
        defender = self._defender
        phase_actions = (
            () if result.get("invalid_action") else self._last_defender_actions
        )
        phase_events = (
            () if result.get("invalid_action") else self._last_defender_events
        )
        result.update(
            attacker_decision_count=self._reward_action_count(),
            defender_seed=None if defender is None else defender.seed,
            defender_policy=None if defender is None else defender.policy.value,
            defender_action_count=0 if defender is None else len(defender.actions),
            defender_phase_actions=phase_actions,
            defender_phase_events=phase_events,
            defender_phase_damage_to_attackers=sum(
                event.amount
                for event in phase_events
                if isinstance(event, DamageEvent)
                and event.target_kind == TargetKind.UNIT
                and self.game.state.units.view(event.target_id).owner == Owner.ATTACKER
            ),
            alive_attackers=len(self.game.state.units.live_ids(Owner.ATTACKER)),
            alive_defenders=len(self.game.state.units.live_ids(Owner.DEFENDER)),
            episode_action_trace=self.game.actions
            if self.game.state.outcome is not None
            else None,
        )
        return result

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        previous = (
            self._defender,
            self._last_defender_actions,
            self._last_defender_events,
        )
        self._defender = None
        self._last_defender_actions = ()
        self._last_defender_events = ()
        try:
            observation, info = super().reset(seed=seed, options=options)
            if self.game.state.units.live_ids(Owner.DEFENDER):
                self._defender = ScriptedDefender(
                    self.game.seed,
                    self._defender_policy,
                    max_actions=self._defender_max_actions,
                )
        except BaseException:
            (
                self._defender,
                self._last_defender_actions,
                self._last_defender_events,
            ) = previous
            raise
        return observation, self._candidate_info(info)

    def _after_selected_action(self, action) -> tuple:
        self._last_defender_actions = ()
        self._last_defender_events = ()
        if (
            isinstance(action, EndTurn)
            and self._defender is not None
            and self.game.state.active_owner == Owner.DEFENDER
            and self.game.state.outcome is None
        ):
            before = len(self.game.events)
            phase = self._defender.run_phase(self.game)
            self._last_defender_actions = phase.actions
            self._last_defender_events = self.game.events[before:]
        return self._last_defender_events

    def _reward_action_count(self) -> int:
        defender_count = 0 if self._defender is None else len(self._defender.actions)
        return len(self.game.actions) - defender_count

    def step(self, action: int):
        defender = self._defender
        prior_phase = (self._last_defender_actions, self._last_defender_events)
        if defender is not None:
            prior_rng = defender._path_rng.getstate()
            prior_length = len(defender._actions)
        try:
            return super().step(action)
        except BaseException:
            if defender is not None:
                defender._path_rng.setstate(prior_rng)
                del defender._actions[prior_length:]
            self._last_defender_actions, self._last_defender_events = prior_phase
            raise
