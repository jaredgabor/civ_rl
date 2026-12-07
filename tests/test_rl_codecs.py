"""Action identity, exact masks, observation sufficiency, and isolation."""

from dataclasses import replace

import numpy as np
import pytest

from engine.actions import EndTurn, MeleeAttack, Move, RangedAttack
from engine.game import Game
from engine.scenarios import InitialSiegeScenario, ScenarioSpec, make_initial_siege
from engine.traces import INITIAL_VICTORY_TRACE
from engine.types import Owner, TargetKind
from replay.codec import decode_scenario, encode_scenario
from rl.actions import (
    ACTION_CATALOG,
    ACTION_COUNT,
    action_mask,
    decode_action,
    encode_action,
)
from rl.observation import OBSERVATION_SIZE, encode_observation, validate_scenario


def test_catalog_exhaustive_round_trip_and_specific_indices() -> None:
    assert len(set(ACTION_CATALOG)) == ACTION_COUNT == 115
    for index, action in enumerate(ACTION_CATALOG):
        assert decode_action(np.int64(index)) == action
        assert encode_action(action) == index
    assert decode_action(0) == Move(0, (0, 0))
    assert decode_action(38 + 36) == MeleeAttack(1, TargetKind.CITY, 0)
    assert decode_action(76 + 37) == RangedAttack(2, TargetKind.CITY, 0)
    assert decode_action(114) == EndTurn(Owner.ATTACKER)


@pytest.mark.parametrize(
    "value", [-1, 115, True, np.bool_(False), 1.0, "1", np.array([1])]
)
def test_bad_action_ids_rejected(value) -> None:
    with pytest.raises(ValueError):
        decode_action(value)


@pytest.mark.parametrize(
    "action",
    [
        Move(3, (0, 0)),
        Move(0, (6, 0)),
        Move(True, (0, 0)),
        Move(0, (True, 0)),
        Move(0, [0, 0]),
        EndTurn(Owner.DEFENDER),
        RangedAttack(2, TargetKind.UNIT, 0),
        MeleeAttack(0, TargetKind.CITY, 1),
    ],
)
def test_actions_outside_catalog_rejected(action) -> None:
    with pytest.raises(ValueError):
        encode_action(action)


def assert_exact_mask(game: Game) -> None:
    before = game.snapshot()
    mask = action_mask(game)
    assert mask.dtype == np.bool_
    assert mask.shape == (115,)
    assert {decode_action(index) for index in np.flatnonzero(mask)} == set(
        game.legal_actions()
    )
    assert game.snapshot() == before
    mask[:] = False
    assert action_mask(game).any() == (game.state.outcome is None)


def test_victory_trace_masks_and_observations_are_pure_and_complete() -> None:
    game = make_initial_siege()
    opening = encode_observation(game.snapshot(), 0)
    assert opening.shape == (OBSERVATION_SIZE,) and opening.dtype == np.float32
    assert not opening[36:].any()
    np.testing.assert_allclose(opening[:10], [0.6, 0.2, 1, 1, 1, 0, 0, 1, 0, 0])
    np.testing.assert_allclose(opening[30:36], [0.6, 0.6, 1, 1, 0.05, 0])
    for action in INITIAL_VICTORY_TRACE.actions:
        assert_exact_mask(game)
        assert action_mask(game)[encode_action(action)]
        game.apply(action)
        observation = encode_observation(game.snapshot(), len(game.actions))
        assert (0 <= observation).all() and (observation <= 1).all()
    assert_exact_mask(game)
    assert not action_mask(game).any()
    assert encode_observation(game.snapshot(), len(game.actions))[33] == 0  # Captured.
    assert opening[33] == 1  # Earlier observation did not change.


def test_interleaving_and_flags_exhaustion_and_dead_slots() -> None:
    game = make_initial_siege()
    for action in (Move(0, (3, 0)), Move(2, (1, 2)), Move(0, (2, 0))):
        assert action_mask(game)[encode_action(action)]
        game.apply(action)
    assert not action_mask(game)[:38].any()
    assert action_mask(game)[76:114].any()
    observation = encode_observation(game.snapshot(), len(game.actions))
    assert observation[3] == 0 and observation[5] == 1
    assert observation[23] == 0.5 and observation[25] == 1
    assert game.state.turn == 1
    game.state.units.kill(1)
    observation = encode_observation(game.snapshot(), len(game.actions))
    assert observation[12:15].tolist() == [0, 0, 0]
    assert observation[17] == 1  # Retains warrior type and slot.
    assert not action_mask(game)[38:76].any()
    assert_exact_mask(game)


def test_zero_hp_city_remains_observably_uncaptured() -> None:
    game = make_initial_siege()
    for action in INITIAL_VICTORY_TRACE.actions[:-1]:
        game.apply(action)
    observation = encode_observation(game.snapshot(), len(game.actions))
    assert observation[32:34].tolist() == [0, 1]


def test_scenario_contract_rejects_unobserved_variants() -> None:
    canonical = decode_scenario(encode_scenario(InitialSiegeScenario()))
    assert type(canonical) is ScenarioSpec
    validate_scenario(canonical)
    for changed in (
        replace(canonical, turn_limit=19),
        replace(canonical, rules=replace(canonical.rules, city_heal=9)),
        replace(canonical, units=canonical.units[:2]),
        replace(canonical, rivers=(((0, 0), (0, 1)),)),
    ):
        with pytest.raises(ValueError, match="canonical"):
            validate_scenario(changed)
