"""Pure entity observation and generalized candidate contract."""

from dataclasses import FrozenInstanceError

import pytest

from engine.actions import EndTurn, Move
from engine.game import Game
from engine.scenarios import (
    CityPlacement,
    InitialSiegeScenario,
    ScenarioSpec,
    UnitPlacement,
)
from engine.types import Feature, Owner, Terrain, UnitKind
from rl.candidates import action_key
from rl.entity_observation import (
    CITY_TOKEN_OFFSET,
    MAX_CITIES,
    MAX_TILES,
    MAX_UNITS,
    TOKEN_CAPACITY,
    UNIT_TOKEN_OFFSET,
    build_entity_candidate_snapshot,
    build_entity_state,
    entity_action_from_key,
    entity_action_key,
)


def varied_scenario(width: int = 8, height: int = 5) -> ScenarioSpec:
    terrain = [[int(Terrain.PLAINS)] * width for _ in range(height)]
    features = [[int(Feature.NONE)] * width for _ in range(height)]
    terrain[0][0] = int(Terrain.HILLS)
    terrain[0][1] = int(Terrain.MOUNTAINS)
    features[1][1] = int(Feature.WOODS)
    return ScenarioSpec(
        name=f"entity-{width}x{height}",
        version=1,
        width=width,
        height=height,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1)),
            UnitPlacement(Owner.ATTACKER, UnitKind.ARCHER, (3, 2)),
            UnitPlacement(Owner.DEFENDER, UnitKind.SLINGER, (1, width - 1)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (height - 1, width - 1)),),
        terrain=tuple(tuple(row) for row in terrain),
        features=tuple(tuple(row) for row in features),
        rivers=(((2, 1), (2, 2)),),
    )


@pytest.mark.parametrize(
    "action",
    [Move(19, (11, 11)), EndTurn(Owner.ATTACKER), EndTurn(Owner.DEFENDER)],
)
def test_generalized_action_keys_round_trip(action) -> None:
    assert entity_action_from_key(entity_action_key(action)) == action


def test_v1_action_keys_remain_identical_on_six_by_six() -> None:
    game = Game(InitialSiegeScenario())
    for action in game.legal_actions():
        assert entity_action_key(action) == action_key(action)


@pytest.mark.parametrize("dimensions", [(6, 6), (8, 5), (12, 12)])
def test_entity_state_covers_rectangular_boards_and_varied_rosters(dimensions) -> None:
    width, height = dimensions
    scenario = (
        InitialSiegeScenario()
        if dimensions == (6, 6)
        else varied_scenario(width, height)
    )
    game = Game(scenario, seed=13)
    before = game.snapshot()
    entities = build_entity_state(game)
    assert game.snapshot() == before
    assert entities.tile_mask.sum() == width * height
    assert entities.unit_mask.sum() == len(scenario.units)
    assert entities.city_mask.sum() == 1
    assert len(entities.tile_token_by_position) == width * height
    assert len(entities.unit_token_by_id) == len(scenario.units)
    assert entities.objective_ref[0] == CITY_TOKEN_OFFSET
    assert entities.global_features[2] == 1
    assert entities.global_features[8] == 1
    assert not entities.tile_mask[width * height :].any()
    assert (entities.tile_keys[width * height :] == -1).all()
    assert not entities.unit_mask[len(scenario.units) :].any()
    assert (entities.unit_keys[len(scenario.units) :] == -1).all()


def test_entity_arrays_are_immutable_fresh_and_lossless() -> None:
    game = Game(varied_scenario())
    first = build_entity_state(game)
    second = build_entity_state(game)
    assert first.digest == second.digest
    for name, array in first.arrays().items():
        assert not array.flags.writeable, name
        with pytest.raises(ValueError):
            array.setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        first.digest = "bad"  # type: ignore[misc]
    assert first.tile_token_by_position[(2, 1)] < UNIT_TOKEN_OFFSET
    assert first.unit_token_by_id[0] == UNIT_TOKEN_OFFSET
    with pytest.raises(TypeError):
        first.unit_token_by_id[0] = 3  # type: ignore[index]
    assert TOKEN_CAPACITY == 1 + MAX_TILES + MAX_UNITS + MAX_CITIES


def test_candidate_snapshot_references_exact_typed_actions_without_mutation() -> None:
    game = Game(varied_scenario())
    before = game.snapshot()
    decision = build_entity_candidate_snapshot(game, episode_identity="varied")
    assert game.snapshot() == before
    assert decision.action_keys == tuple(sorted(decision.action_keys))
    assert decision.actions[-1] == EndTurn(Owner.ATTACKER)
    assert tuple(decision.references[-1]) == (-1, -1)
    for action, references in zip(
        decision.actions[:-1], decision.references[:-1], strict=True
    ):
        assert references[0] == decision.entities.unit_token_by_id[action.unit_id]
        if isinstance(action, Move):
            assert (
                references[1]
                == decision.entities.tile_token_by_position[action.destination]
            )
    assert not decision.references.flags.writeable


def test_river_directions_and_owner_role_are_observable() -> None:
    game = Game(varied_scenario())
    entities = build_entity_state(game)
    source = (
        game.state.map.position_to_index((2, 1))
        if hasattr(game.state.map, "position_to_index")
        else 2 * 8 + 1
    )
    target = 2 * 8 + 2
    assert entities.tile_features[source, 11:17].sum() == 1
    assert entities.tile_features[target, 11:17].sum() == 1
    assert set(entities.unit_owners[:3]) == {1, 2}
    game.state.active_owner = Owner.DEFENDER
    game.state.validate()
    defender_turn = build_entity_state(game)
    assert defender_turn.global_features[2] == 0
    assert set(defender_turn.unit_owners[:3]) == {1, 2}


def test_dead_units_are_removed_while_surviving_ids_remain_lossless() -> None:
    game = Game(InitialSiegeScenario())
    game.state.units.kill(0)
    game.state.validate()
    entities = build_entity_state(game)
    assert entities.unit_mask.sum() == 2
    assert tuple(entities.unit_keys[:2]) == (1, 2)
    assert 0 not in entities.unit_token_by_id
    assert entities.unit_token_by_id[1] == UNIT_TOKEN_OFFSET


def test_out_of_contract_geometry_fails_instead_of_clipping() -> None:
    with pytest.raises(ValueError, match="12x12"):
        build_entity_state(Game(varied_scenario(13, 5)))


def test_noncanonical_generalized_keys_are_rejected() -> None:
    with pytest.raises(ValueError, match="noncanonical"):
        entity_action_from_key((1, 0, 0, 1, -1, 0, 0))
