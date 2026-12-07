"""Dynamic candidate identity, descriptors, ordering, and immutable snapshots."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from engine.actions import EndTurn, MeleeAttack, Move, RangedAttack
from engine.game import Game
from engine.scenarios import (
    CityPlacement,
    InitialSiegeScenario,
    ScenarioSpec,
    UnitPlacement,
)
from engine.types import Owner, TargetKind, UnitKind
from rl.actions import action_mask, decode_action
from rl.candidates import (
    ACTION_KEY_SIZE,
    DESCRIPTOR_SIZE,
    CandidateSnapshot,
    action_from_key,
    action_key,
    build_candidate_snapshot,
    candidate_descriptor,
)


@pytest.mark.parametrize(
    "action",
    [
        Move(19, (5, 0)),
        MeleeAttack(18, TargetKind.CITY, 9),
        RangedAttack(17, TargetKind.UNIT, 16),
        EndTurn(Owner.ATTACKER),
        EndTurn(Owner.DEFENDER),
    ],
)
def test_action_keys_are_lossless_without_catalog_identity(action) -> None:
    key = action_key(action)
    assert len(key) == ACTION_KEY_SIZE
    assert action_from_key(key) == action


@pytest.mark.parametrize(
    "key",
    [
        (1, 20, -1, 1, -1, 0, 0),
        (1, 0, -1, 1, -1, 6, 0),
        (2, 0, -1, 1, 0, -1, -1),
        (3, 0, -1, 3, 10, -1, -1),
        (4, -1, 1, 0, -1, -1, 0),
        (9, -1, -1, -1, -1, -1, -1),
        (1, 0, -1, 1, -1, 0),
        (1, True, -1, 1, -1, 0, 0),
    ],
)
def test_action_keys_reject_overflow_and_noncanonical_fields(key) -> None:
    with pytest.raises(ValueError):
        action_from_key(key)


def test_snapshot_matches_legacy_legality_and_is_stable_read_only() -> None:
    game = Game(InitialSiegeScenario(), seed=11)
    before = game.snapshot()
    first = build_candidate_snapshot(game, episode_identity="episode-11")
    second = build_candidate_snapshot(game, episode_identity="episode-11")
    assert game.snapshot() == before
    assert first.actions == second.actions
    assert first.action_keys == tuple(sorted(first.action_keys))
    assert first.actions[-1] == EndTurn(Owner.ATTACKER)
    assert first.decision_digest == second.decision_digest
    assert (
        set(first.actions)
        == set(game.legal_actions())
        == {decode_action(index) for index in np.flatnonzero(action_mask(game))}
    )
    assert first.descriptors.shape == (first.candidate_count, DESCRIPTOR_SIZE)
    assert first.key_array.shape == (first.candidate_count, ACTION_KEY_SIZE)
    assert first.descriptors.dtype == np.float32
    assert first.key_array.dtype == np.int32
    assert not first.descriptors.flags.writeable
    assert not first.key_array.flags.writeable
    with pytest.raises(ValueError):
        first.descriptors.setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        first.action_count = 2  # type: ignore[misc]
    end = first.descriptors[-1]
    np.testing.assert_array_equal(end[:4], [0, 0, 0, 1])
    assert not end[4:].any()


def test_move_and_attack_descriptors_encode_observable_relationships() -> None:
    game = Game(InitialSiegeScenario())
    move = candidate_descriptor(game.state, Move(0, (2, 1)))
    assert move.shape == (DESCRIPTOR_SIZE,)
    assert move[0] == move[4] == move[5] == move[8] == 1
    assert move[17] == move[19] == move[29] == move[33] == 1
    assert move[38] == 0.25 and move[39] == move[40] == 0
    np.testing.assert_allclose(move[34:38], [0, 0.125, -0.125, 0.125])

    attack = candidate_descriptor(game.state, MeleeAttack(0, TargetKind.CITY, 0))
    assert attack[1] == attack[18] == attack[21] == attack[25] == 1
    assert attack[27] == 1 and attack[24] == 1
    assert not attack[38:].any()

    with pytest.raises(ValueError, match="city targets"):
        candidate_descriptor(game.state, RangedAttack(2, TargetKind.UNIT, 0))


def test_larger_roster_uses_unit_ids_beyond_legacy_slots() -> None:
    scenario = ScenarioSpec(
        name="candidate-larger-roster",
        version=1,
        width=6,
        height=6,
        units=tuple(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, position)
            for position in ((0, 0), (0, 2), (0, 4), (2, 0), (2, 2), (2, 4))
        ),
        cities=(CityPlacement(Owner.DEFENDER, (5, 5)),),
    )
    game = Game(scenario)
    snapshot = build_candidate_snapshot(game, episode_identity="large")
    assert any(getattr(action, "unit_id", -1) == 5 for action in snapshot.actions)
    assert any(key[1] == 5 for key in snapshot.action_keys)
    assert all(
        action_from_key(key) == action
        for key, action in zip(snapshot.action_keys, snapshot.actions)
    )


def test_duplicate_discovery_and_action_count_mismatch_fail_without_mutation() -> None:
    game = Game(InitialSiegeScenario())
    before = game.snapshot()
    original = game.legal_actions
    actions = original()
    game.legal_actions = lambda: (*actions, actions[0])  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="duplicate"):
        build_candidate_snapshot(game, episode_identity="duplicate")
    assert game.snapshot() == before
    game.legal_actions = original  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="action count"):
        build_candidate_snapshot(game, episode_identity="bad-count", action_count=1)


def test_snapshot_constructor_rejects_writable_arrays() -> None:
    with pytest.raises(ValueError, match="read-only"):
        CandidateSnapshot(
            "episode",
            0,
            (),
            (),
            np.empty((0, DESCRIPTOR_SIZE), dtype=np.float32),
            np.empty((0, ACTION_KEY_SIZE), dtype=np.int32),
            "0" * 64,
            "1" * 64,
        )
