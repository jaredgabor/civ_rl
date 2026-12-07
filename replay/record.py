"""Self-contained episode records, consistency verification, and step/seek."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from engine.actions import Action, Event, IllegalAction
from engine.game import Game
from engine.scenarios import ScenarioSpec
from engine.state import StateSnapshot
from engine.types import Outcome
from replay.codec import (
    array,
    canonical_json,
    decode_action,
    decode_event,
    decode_scenario,
    decode_snapshot,
    encode_action,
    encode_event,
    encode_scenario,
    encode_snapshot,
    enum_value,
    integer,
    object_fields,
    string,
)

SCHEMA_VERSION = 1
RULESET_VERSION = 1


class ReplayMismatch(ValueError):
    """Saved episode disagrees with the deterministic engine or its digest."""


def truth_digest(events: tuple[Event, ...], final_snapshot: StateSnapshot) -> str:
    truth = {
        "events": [encode_event(event) for event in events],
        "final_snapshot": encode_snapshot(final_snapshot),
    }
    return hashlib.sha256(canonical_json(truth).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ReplayRecord:
    schema_version: int
    ruleset_version: int
    scenario: ScenarioSpec
    seed: int
    actions: tuple[Action, ...]
    events: tuple[Event, ...]
    outcome: Outcome | None
    final_snapshot: StateSnapshot
    digest: str

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "ruleset_version": self.ruleset_version,
            "scenario": encode_scenario(self.scenario),
            "seed": self.seed,
            "actions": [encode_action(action) for action in self.actions],
            "events": [encode_event(event) for event in self.events],
            "outcome": None if self.outcome is None else self.outcome.value,
            "final_snapshot": encode_snapshot(self.final_snapshot),
            "digest": self.digest,
        }

    @classmethod
    def from_dict(cls, value: object) -> "ReplayRecord":
        data = object_fields(
            value,
            {
                "schema_version",
                "ruleset_version",
                "scenario",
                "seed",
                "actions",
                "events",
                "outcome",
                "final_snapshot",
                "digest",
            },
            "replay",
        )
        schema_version = integer(data["schema_version"], "schema_version")
        ruleset_version = integer(data["ruleset_version"], "ruleset_version")
        if schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported replay schema version: {schema_version}")
        if ruleset_version != RULESET_VERSION:
            raise ValueError(f"unsupported ruleset version: {ruleset_version}")
        outcome = data["outcome"]
        digest = string(data["digest"], "digest")
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("digest must be a lowercase SHA-256 hex string")
        return cls(
            schema_version=schema_version,
            ruleset_version=ruleset_version,
            scenario=decode_scenario(data["scenario"]),
            seed=integer(data["seed"], "seed"),
            actions=tuple(
                decode_action(item) for item in array(data["actions"], "actions")
            ),
            events=tuple(
                decode_event(item) for item in array(data["events"], "events")
            ),
            outcome=None
            if outcome is None
            else enum_value(Outcome, outcome, "outcome"),
            final_snapshot=decode_snapshot(data["final_snapshot"]),
            digest=digest,
        )

    def save(self, path: str | Path) -> Path:
        """Write a JSON record only to the explicit caller-supplied path."""
        destination = Path(path)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        return destination

    def verify(self) -> Game:
        """Re-run actions and compare saved events, final state, outcome, and digest."""
        if (
            self.schema_version != SCHEMA_VERSION
            or self.ruleset_version != RULESET_VERSION
        ):
            raise ReplayMismatch("unsupported schema or ruleset version")
        expected_digest = truth_digest(self.events, self.final_snapshot)
        if self.digest != expected_digest:
            raise ReplayMismatch("saved events/final snapshot digest mismatch")
        if self.outcome != self.final_snapshot.outcome:
            raise ReplayMismatch("record outcome differs from final snapshot outcome")
        game = Game(self.scenario, seed=self.seed)
        offset = 0
        for index, action in enumerate(self.actions):
            try:
                actual = game.apply(action)
            except IllegalAction as exc:
                raise ReplayMismatch(f"action {index} is illegal: {exc}") from exc
            saved = self.events[offset : offset + len(actual)]
            if saved != actual:
                raise ReplayMismatch(f"action {index} events differ from saved events")
            offset += len(actual)
        if offset != len(self.events):
            raise ReplayMismatch(
                f"saved event count differs: used {offset}, stored {len(self.events)}"
            )
        if game.snapshot() != self.final_snapshot:
            raise ReplayMismatch("final snapshot differs from replayed state")
        if game.state.outcome != self.outcome:
            raise ReplayMismatch("terminal outcome differs from replayed state")
        return game


def record_game(game: Game) -> ReplayRecord:
    """Capture current episode truth; can also record a nonterminal prefix."""
    snapshot = game.snapshot()
    record = ReplayRecord(
        schema_version=SCHEMA_VERSION,
        ruleset_version=RULESET_VERSION,
        scenario=game.scenario,
        seed=game.seed,
        actions=game.actions,
        events=game.events,
        outcome=snapshot.outcome,
        final_snapshot=snapshot,
        digest=truth_digest(game.events, snapshot),
    )
    record.verify()
    return record


def _reject_duplicates(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def load_record(path: str | Path) -> ReplayRecord:
    """Load and verify a replay from an explicit JSON path."""
    data = json.loads(Path(path).read_text(), object_pairs_hook=_reject_duplicates)
    record = ReplayRecord.from_dict(data)
    record.verify()
    return record


@dataclass(frozen=True, slots=True)
class ReplayFrame:
    index: int  # Number of actions already applied; zero is the opening frame.
    snapshot: StateSnapshot
    action: Action | None
    events: tuple[Event, ...]


class ReplayPlayer:
    """Verified, seekable playback with no checkpoints or mutable record state."""

    def __init__(self, record: ReplayRecord) -> None:
        record.verify()
        self.record = record
        self._game = Game(record.scenario, seed=record.seed)
        self.index = 0

    def frame(self) -> ReplayFrame:
        action = None if self.index == 0 else self.record.actions[self.index - 1]
        events = (
            ()
            if self.index == 0
            else tuple(
                event
                for event in self._game.events
                if event.action_id == self.index - 1
            )
        )
        return ReplayFrame(self.index, self._game.snapshot(), action, events)

    def step(self) -> ReplayFrame:
        if self.index >= len(self.record.actions):
            raise IndexError("replay is at the final recorded action")
        self._game.apply(self.record.actions[self.index])
        self.index += 1
        return self.frame()

    def seek(self, index: int) -> ReplayFrame:
        if type(index) is not int or not 0 <= index <= len(self.record.actions):
            raise IndexError(
                f"replay frame index must be 0..{len(self.record.actions)}"
            )
        self._game = Game(self.record.scenario, seed=self.record.seed)
        self.index = 0
        for _ in range(index):
            self.step()
        return self.frame()
