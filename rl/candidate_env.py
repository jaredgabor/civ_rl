"""Gymnasium candidate-index boundary with immutable decision-local lists."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from rl.candidates import (
    ACTION_KEY_SIZE,
    ACTION_KEY_VERSION,
    CANDIDATE_ACTION_VERSION,
    CANDIDATE_ORDER_VERSION,
    CANDIDATE_SNAPSHOT_VERSION,
    DEFAULT_CANDIDATE_CAPACITY,
    DESCRIPTOR_SIZE,
    DESCRIPTOR_VERSION,
    OUTER_OBSERVATION_VERSION,
    CandidateSnapshot,
    build_candidate_snapshot,
)
from rl.config import CONFIG_VERSION, REWARD_VERSION
from rl.env import CivSiegeEnv
from rl.observation import OBSERVATION_V3_SIZE, encode_observation
from rl.rewards import transition_reward


def candidate_contract_versions() -> dict[str, int]:
    return {
        "config": CONFIG_VERSION,
        "observation": OUTER_OBSERVATION_VERSION,
        "state_observation": 3,
        "action": CANDIDATE_ACTION_VERSION,
        "descriptor": DESCRIPTOR_VERSION,
        "action_key": ACTION_KEY_VERSION,
        "candidate_order": CANDIDATE_ORDER_VERSION,
        "candidate_snapshot": CANDIDATE_SNAPSHOT_VERSION,
        "reward": REWARD_VERSION,
    }


class CandidateCivSiegeEnv(CivSiegeEnv):
    """Dynamic legal candidates addressed by indices local to one decision."""

    def __init__(
        self, *args, candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY, **kwargs
    ):
        if type(candidate_capacity) is not int or candidate_capacity <= 0:
            raise ValueError("candidate capacity must be a positive integer")
        super().__init__(*args, **kwargs)
        if self.environment.observation_version != 3:
            raise ValueError("candidate environment requires state observation v3")
        self.candidate_capacity = candidate_capacity
        self.action_space = spaces.Discrete(candidate_capacity)
        key_high = np.broadcast_to(
            np.asarray([4, 19, 2, 3, 19, 5, 5], dtype=np.int32),
            (candidate_capacity, ACTION_KEY_SIZE),
        ).copy()
        self.observation_space = spaces.Dict(
            {
                "state": spaces.Box(0.0, 1.0, (OBSERVATION_V3_SIZE,), dtype=np.float32),
                "candidate_features": spaces.Box(
                    -1.0,
                    1.0,
                    (candidate_capacity, DESCRIPTOR_SIZE),
                    dtype=np.float32,
                ),
                "candidate_keys": spaces.Box(
                    np.full((candidate_capacity, ACTION_KEY_SIZE), -1, dtype=np.int32),
                    key_high,
                    dtype=np.int32,
                ),
                "candidate_mask": spaces.MultiBinary(candidate_capacity),
            }
        )
        self._candidate_snapshot: CandidateSnapshot | None = None
        self._episode_serial = 0

    @property
    def candidate_snapshot(self) -> CandidateSnapshot:
        self._require_reset()
        if self._candidate_snapshot is None:  # pragma: no cover - invariant guard
            raise RuntimeError("candidate snapshot is unavailable")
        return self._candidate_snapshot

    def _episode_identity(self) -> str:
        layout_id = "canonical" if self._layout is None else self._layout.layout_id
        return (
            f"candidate-episode-{self._episode_serial}:"
            f"{layout_id}:engine-seed-{self.game.seed}"
        )

    def _reset_observation(self) -> np.ndarray:
        """The candidate reset installs and returns its Dict after base reset."""
        return np.empty(0, dtype=np.float32)

    def _build_candidates(self) -> CandidateSnapshot:
        snapshot = build_candidate_snapshot(
            self.game,
            episode_identity=self._episode_identity(),
            action_count=len(self.game.actions),
        )
        if snapshot.candidate_count > self.candidate_capacity:
            raise ValueError(
                f"legal candidate count {snapshot.candidate_count} exceeds "
                f"configured capacity {self.candidate_capacity}"
            )
        return snapshot

    def _observation(self) -> dict[str, np.ndarray]:
        candidates = self.candidate_snapshot
        count = candidates.candidate_count
        features = np.zeros(
            (self.candidate_capacity, DESCRIPTOR_SIZE), dtype=np.float32
        )
        keys = np.full((self.candidate_capacity, ACTION_KEY_SIZE), -1, dtype=np.int32)
        mask = np.zeros(self.candidate_capacity, dtype=np.int8)
        features[:count] = candidates.descriptors
        keys[:count] = candidates.key_array
        mask[:count] = 1
        return {
            "state": encode_observation(
                self.game.snapshot(), len(self.game.actions), version=3
            ),
            "candidate_features": features,
            "candidate_keys": keys,
            "candidate_mask": mask,
        }

    def _candidate_info(
        self,
        info: dict[str, Any],
        *,
        decision: CandidateSnapshot | None = None,
        selected_index: int | None = None,
        selected_key: tuple[int, ...] | None = None,
    ) -> dict[str, Any]:
        current = self.candidate_snapshot
        result = dict(info)
        result.update(
            contract_versions=candidate_contract_versions(),
            candidate_capacity=self.candidate_capacity,
            candidate_count=current.candidate_count,
            decision_digest=current.decision_digest,
            descriptor_version=DESCRIPTOR_VERSION,
            action_key_version=ACTION_KEY_VERSION,
            candidate_order_version=CANDIDATE_ORDER_VERSION,
            selected_candidate_index=selected_index,
            selected_action_key=selected_key,
            selected_candidate_count=None
            if decision is None
            else decision.candidate_count,
            selected_decision_digest=None
            if decision is None
            else decision.decision_digest,
        )
        return result

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        previous = (
            self.game,
            self._ready,
            self._last_action,
            self._last_events,
            self._layout,
            self._candidate_snapshot,
            self._episode_serial,
        )
        try:
            _, info = super().reset(seed=seed, options=options)
            self._episode_serial += 1
            self._candidate_snapshot = self._build_candidates()
        except BaseException:
            (
                self.game,
                self._ready,
                self._last_action,
                self._last_events,
                self._layout,
                self._candidate_snapshot,
                self._episode_serial,
            ) = previous
            raise
        return self._observation(), self._candidate_info(info)

    def action_masks(self) -> np.ndarray:
        count = self.candidate_snapshot.candidate_count
        mask = np.zeros(self.candidate_capacity, dtype=np.bool_)
        mask[:count] = True
        return mask

    @staticmethod
    def _normalize_index(value: object) -> int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise ValueError("candidate index must be an integer")
        return int(value)

    def checked_step(self, decision_digest: str, action: int):
        if decision_digest != self.candidate_snapshot.decision_digest:
            raise ValueError("stale candidate decision digest")
        return self.step(action)

    def _after_selected_action(self, action) -> tuple:
        """Allow a scripted opponent to finish before the next agent decision."""
        return ()

    def _reward_action_count(self) -> int:
        return len(self.game.actions)

    def step(self, action: int):
        self._require_reset()
        if self.game.state.outcome is not None:
            raise RuntimeError("episode has terminated; reset before another step")
        index = self._normalize_index(action)
        decision = self.candidate_snapshot
        if not 0 <= index < decision.candidate_count:
            return (
                self._observation(),
                -1.0,
                False,
                False,
                self._candidate_info(
                    self._info(invalid_action=True, task_reward=-1.0),
                    decision=decision,
                    selected_index=index,
                ),
            )

        decoded = decision.actions[index]
        selected_key = decision.action_keys[index]
        before = self.game.snapshot()
        prior_state = self.game.state
        prior_action_length = len(self.game._actions)
        prior_event_length = len(self.game._events)
        prior_last_action, prior_last_events = self._last_action, self._last_events
        try:
            events = self.game.apply(decoded)
            phase_events = self._after_selected_action(decoded)
            self._last_action, self._last_events = decoded, (*events, *phase_events)
            after = self.game.snapshot()
            reward = transition_reward(
                before,
                after,
                self.config,
                action_count=self._reward_action_count(),
                rules=self.game.scenario.rules,
            )
            self._candidate_snapshot = self._build_candidates()
        except BaseException:
            self.game.state = prior_state
            del self.game._actions[prior_action_length:]
            del self.game._events[prior_event_length:]
            self._last_action, self._last_events = prior_last_action, prior_last_events
            self._candidate_snapshot = decision
            raise
        return (
            self._observation(),
            reward.total,
            after.outcome is not None,
            False,
            self._candidate_info(
                self._info(
                    task_reward=reward.task,
                    shaping_reward=reward.shaping,
                    outcome_score=reward.outcome_score,
                    reward_compensation=reward.compensation,
                ),
                decision=decision,
                selected_index=index,
                selected_key=selected_key,
            ),
        )

    def close(self) -> None:
        self._candidate_snapshot = None
        super().close()
