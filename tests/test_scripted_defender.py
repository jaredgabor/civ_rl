"""Focused policy behavior, seed lineage, and bounded defender-phase replay."""

from dataclasses import replace

import pytest

from engine.actions import EndTurn, MeleeAttack, Move, RangedAttack
from engine.game import Game
from engine.map import HexMap
from engine.scenarios import CityPlacement, ScenarioSpec, UnitPlacement
from engine.scripted_defender import (
    DefenderPolicy,
    ScriptedDefender,
    run_scripted_defender_phase,
    sample_defender_policy,
)
from engine.types import Outcome, Owner, TargetKind, Terrain, UnitKind
from engine.visibility import intermediate_tiles


def city_route_scenario() -> ScenarioSpec:
    return ScenarioSpec(
        name="scripted-city-route",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (5, 0)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (0, 2)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (2, 2)),),
    )


def test_policy_is_sampled_once_and_recorded_across_episode_phases() -> None:
    scenario = city_route_scenario()
    game = Game(scenario, seed=43)
    controller = ScriptedDefender(seed=game.seed)
    assert controller.policy == sample_defender_policy(43)
    for _ in range(2):
        game.apply(EndTurn(Owner.ATTACKER))
        result = controller.run_phase(game)
        assert (result.seed, result.policy) == (43, controller.policy)
        assert result.actions[-1] == EndTurn(Owner.DEFENDER)
        assert game.state.active_owner == Owner.ATTACKER
    assert controller.actions == tuple(
        action
        for action in game.actions
        if getattr(action, "owner", None) == Owner.DEFENDER
        or getattr(action, "unit_id", None) == 1
    )
    assert controller.run_phase(game).actions == ()
    assert sample_defender_policy(43) == controller.policy


def test_aggressive_attacks_lowest_hp_then_lowest_unit_id() -> None:
    scenario = ScenarioSpec(
        name="aggressive-target-ties",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 2)),
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1)),
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 3)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (2, 2)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (5, 5)),),
    )
    game = Game(scenario)
    game.apply(EndTurn(Owner.ATTACKER))
    for unit_id, damage in enumerate((60, 60, 20)):
        game.state.units.damage(unit_id, damage)
    result = ScriptedDefender(9, DefenderPolicy.AGGRESSIVE).run_phase(game)
    assert result.actions == (
        MeleeAttack(3, TargetKind.UNIT, 0),
        EndTurn(Owner.DEFENDER),
    )
    assert game.state.units.view(0).hp == 10
    assert game.state.units.view(1).hp == 40


def test_heal_until_full_waits_when_wounded_then_attacks_lowest_hp() -> None:
    scenario = ScenarioSpec(
        name="heal-until-full",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 2)),
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (2, 2)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (5, 5)),),
    )
    wounded = Game(scenario)
    wounded.apply(EndTurn(Owner.ATTACKER))
    wounded.state.units.damage(2, 10)
    result = ScriptedDefender(9, DefenderPolicy.HEAL_UNTIL_FULL).run_phase(wounded)
    assert result.actions == (EndTurn(Owner.DEFENDER),)
    assert wounded.state.units.view(2).hp == 100

    full = Game(scenario)
    full.apply(EndTurn(Owner.ATTACKER))
    full.state.units.damage(1, 20)
    result = ScriptedDefender(9, DefenderPolicy.HEAL_UNTIL_FULL).run_phase(full)
    assert result.actions == (
        MeleeAttack(2, TargetKind.UNIT, 1),
        EndTurn(Owner.DEFENDER),
    )


def test_aggressive_approaches_nearest_enemy_then_attacks() -> None:
    scenario = ScenarioSpec(
        name="aggressive-nearest",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 0)),
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (4, 4)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (0, 0)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (5, 5)),),
    )
    game = Game(scenario)
    game.apply(EndTurn(Owner.ATTACKER))
    result = ScriptedDefender(3, DefenderPolicy.AGGRESSIVE).run_phase(game)
    assert isinstance(result.actions[0], Move)
    assert HexMap(6, 6).distance(result.actions[0].destination, (2, 0)) == 1
    assert result.actions[1:] == (
        MeleeAttack(2, TargetKind.UNIT, 0),
        EndTurn(Owner.DEFENDER),
    )


def test_defensive_garrisons_via_seeded_equal_cost_routes_and_replays() -> None:
    scenario = city_route_scenario()
    first_steps = set()
    for seed in range(16):
        game = Game(scenario, seed=seed)
        game.apply(EndTurn(Owner.ATTACKER))
        controller = ScriptedDefender(seed, DefenderPolicy.DEFENSIVE)
        result = controller.run_phase(game)
        assert len(result.actions) == 3
        assert isinstance(result.actions[0], Move)
        first_steps.add(result.actions[0].destination)
        assert result.actions[1:] == (Move(1, (2, 2)), EndTurn(Owner.DEFENDER))
        assert game.state.unit_at((2, 2)) == 1
        assert controller.actions == result.actions
        replay = Game(scenario, seed=seed)
        for action in game.actions:
            replay.apply(action)
        assert replay.snapshot() == game.snapshot()
        assert replay.events == game.events
    assert first_steps == {(1, 1), (1, 2)}


def test_defensive_uses_open_route_when_other_city_approach_is_blocked() -> None:
    scenario = ScenarioSpec(
        name="defensive-partial-block",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 1)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (0, 2)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (2, 2)),),
    )
    game = Game(scenario)
    game.apply(EndTurn(Owner.ATTACKER))
    result = ScriptedDefender(0, DefenderPolicy.DEFENSIVE).run_phase(game)
    assert result.actions == (
        Move(1, (1, 2)),
        Move(1, (2, 2)),
        EndTurn(Owner.DEFENDER),
    )
    assert game.state.unit_at((2, 2)) == 1


def test_defensive_prefers_lower_movement_cost_route() -> None:
    terrain = [[int(Terrain.PLAINS) for _ in range(6)] for _ in range(6)]
    terrain[1][1] = int(Terrain.HILLS)
    scenario = replace(
        city_route_scenario(), terrain=tuple(tuple(row) for row in terrain)
    )
    game = Game(scenario)
    game.apply(EndTurn(Owner.ATTACKER))
    result = ScriptedDefender(0, DefenderPolicy.DEFENSIVE).run_phase(game)
    assert result.actions == (
        Move(1, (1, 2)),
        Move(1, (2, 2)),
        EndTurn(Owner.DEFENDER),
    )


def test_defensive_attacks_only_lower_hp_units_adjacent_to_city() -> None:
    scenario = ScenarioSpec(
        name="defensive-city-threshold",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1)),
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 2)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (2, 2)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (2, 2)),),
    )
    game = Game(scenario)
    game.apply(EndTurn(Owner.ATTACKER))
    game.state.units.damage(2, 30)  # Defender HP 70.
    game.state.units.damage(0, 30)  # Equal HP is not eligible.
    game.state.units.damage(1, 40)
    result = ScriptedDefender(5, DefenderPolicy.DEFENSIVE).run_phase(game)
    assert result.actions == (
        MeleeAttack(2, TargetKind.UNIT, 1),
        EndTurn(Owner.DEFENDER),
    )

    equal = Game(scenario)
    equal.apply(EndTurn(Owner.ATTACKER))
    equal.state.units.damage(2, 30)
    equal.state.units.damage(0, 30)
    equal.state.units.damage(1, 20)
    assert ScriptedDefender(5, DefenderPolicy.DEFENSIVE).run_phase(equal).actions == (
        EndTurn(Owner.DEFENDER),
    )


def test_passive_stays_put_and_uses_city_adjacency_and_legal_range() -> None:
    scenario = ScenarioSpec(
        name="passive-city-adjacency",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 2)),
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (0, 1)),
            UnitPlacement(Owner.DEFENDER, UnitKind.ARCHER, (0, 2)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (2, 2)),),
    )
    game = Game(scenario)
    game.apply(EndTurn(Owner.ATTACKER))
    game.state.units.damage(1, 80)  # Lowest HP, but not adjacent to city.
    result = ScriptedDefender(7, DefenderPolicy.PASSIVE).run_phase(game)
    assert result.actions == (
        RangedAttack(2, TargetKind.UNIT, 0),
        EndTurn(Owner.DEFENDER),
    )
    assert game.state.units.view(2).position == (0, 2)

    no_target = Game(city_route_scenario())
    no_target.apply(EndTurn(Owner.ATTACKER))
    assert ScriptedDefender(7, DefenderPolicy.PASSIVE).run_phase(no_target).actions == (
        EndTurn(Owner.DEFENDER),
    )
    assert no_target.state.units.view(1).position == (0, 2)


def test_passive_respects_range_two_line_of_sight() -> None:
    source, target = (0, 2), (2, 1)
    scenario = ScenarioSpec(
        name="passive-range-two-visibility",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, target),
            UnitPlacement(Owner.DEFENDER, UnitKind.ARCHER, source),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (2, 2)),),
    )
    visible = Game(scenario)
    visible.apply(EndTurn(Owner.ATTACKER))
    assert ScriptedDefender(8, DefenderPolicy.PASSIVE).run_phase(visible).actions == (
        RangedAttack(1, TargetKind.UNIT, 0),
        EndTurn(Owner.DEFENDER),
    )

    terrain = [[int(Terrain.PLAINS) for _ in range(6)] for _ in range(6)]
    for row, col in intermediate_tiles(HexMap(6, 6), source, target):
        terrain[row][col] = int(Terrain.MOUNTAINS)
    blocked = Game(replace(scenario, terrain=tuple(tuple(row) for row in terrain)))
    blocked.apply(EndTurn(Owner.ATTACKER))
    assert ScriptedDefender(8, DefenderPolicy.PASSIVE).run_phase(blocked).actions == (
        EndTurn(Owner.DEFENDER),
    )


def test_defensive_blocked_city_ends_turn_and_guard_is_finite() -> None:
    city = (2, 2)
    neighbors = HexMap(6, 6).get_neighbors(*city)
    blocked = ScenarioSpec(
        name="defensive-blocked-city",
        version=1,
        width=6,
        height=6,
        units=tuple(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, position)
            for position in neighbors
        )
        + (UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (0, 2)),),
        cities=(CityPlacement(Owner.DEFENDER, city),),
    )
    game = Game(blocked)
    game.apply(EndTurn(Owner.ATTACKER))
    assert ScriptedDefender(1, DefenderPolicy.DEFENSIVE).run_phase(game).actions == (
        EndTurn(Owner.DEFENDER),
    )

    moving = Game(city_route_scenario())
    moving.apply(EndTurn(Owner.ATTACKER))
    guarded = ScriptedDefender(1, DefenderPolicy.DEFENSIVE, max_actions=1)
    with pytest.raises(RuntimeError, match="exceeded its action limit"):
        guarded.run_phase(moving)
    assert len(guarded.actions) == 1
    assert guarded.actions[0] in moving.actions
    assert moving.state.active_owner == Owner.DEFENDER


def test_script_stops_immediately_on_terminal_defender_attack() -> None:
    scenario = ScenarioSpec(
        name="scripted-terminal-attack",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (2, 2)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (5, 5)),),
    )
    game = Game(scenario)
    game.state.units.damage(0, 85)
    game.apply(EndTurn(Owner.ATTACKER))
    controller = ScriptedDefender(2, DefenderPolicy.AGGRESSIVE)
    result = controller.run_phase(game)
    assert result.actions == (MeleeAttack(1, TargetKind.UNIT, 0),)
    assert game.state.outcome == Outcome.ATTACKERS_DESTROYED
    assert game.legal_actions() == ()


def test_one_phase_helper_and_invalid_controller_options() -> None:
    game = Game(city_route_scenario(), seed=13)
    game.apply(EndTurn(Owner.ATTACKER))
    result = run_scripted_defender_phase(game, DefenderPolicy.PASSIVE)
    assert (result.seed, result.policy, result.actions) == (
        13,
        DefenderPolicy.PASSIVE,
        (EndTurn(Owner.DEFENDER),),
    )
    for bad_seed in (-1, True):
        with pytest.raises(ValueError, match="seed"):
            ScriptedDefender(bad_seed)
    with pytest.raises(ValueError, match="policy"):
        ScriptedDefender(0, "passive")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_actions"):
        ScriptedDefender(0, max_actions=0)
