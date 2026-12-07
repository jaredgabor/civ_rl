"""Active defender phases, garrison occupancy, and seeded setups."""

from dataclasses import replace

import pytest

from engine.actions import (
    CaptureEvent,
    DamageEvent,
    DeathEvent,
    EndTurn,
    HealEvent,
    IllegalAction,
    MeleeAttack,
    Move,
    PhaseEvent,
    RangedAttack,
    TerminalEvent,
    TurnEvent,
)
from engine.defended_scenarios import make_defended_city_scenario
from engine.game import Game
from engine.map import HexMap
from engine.rules import STANDARD_RULES, Ruleset
from engine.scenarios import CityPlacement, ScenarioSpec, UnitPlacement
from engine.types import Feature, Outcome, Owner, TargetKind, Terrain, UnitKind
from engine.visibility import intermediate_tiles
from replay.codec import decode_event, encode_event


def close_combat_scenario() -> ScenarioSpec:
    return ScenarioSpec(
        name="defender-close-combat",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 2)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (0, 2)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (0, 0)),),
    )


def garrison_scenario(
    *,
    attacker_kind: UnitKind = UnitKind.WARRIOR,
    defender_kind: UnitKind = UnitKind.WARRIOR,
    rules: Ruleset = STANDARD_RULES,
) -> ScenarioSpec:
    return ScenarioSpec(
        name="defender-garrison-contract",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, attacker_kind, (1, 0)),
            UnitPlacement(Owner.DEFENDER, defender_kind, (1, 1)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (1, 1)),),
        rules=rules,
    )


def test_attacker_end_turn_activates_defender_unit_combat_then_returns() -> None:
    game = Game(close_combat_scenario())
    phase_events = game.apply(EndTurn(Owner.ATTACKER))
    assert game.state.active_owner == Owner.DEFENDER
    assert phase_events == (PhaseEvent(0, Owner.DEFENDER, 1),)

    attack = MeleeAttack(1, TargetKind.UNIT, 0)
    assert attack in game.legal_actions()
    events = game.apply(attack)
    assert events[0].target_kind == TargetKind.UNIT
    assert game.state.units.view(0).hp == 70
    assert game.state.units.view(1).hp == 70

    game.apply(EndTurn(Owner.DEFENDER))
    assert game.state.active_owner == Owner.ATTACKER
    assert game.state.turn == 2


def test_defender_can_move_onto_its_city_tile() -> None:
    game = Game(close_combat_scenario())
    game.apply(EndTurn(Owner.ATTACKER))
    first = Move(1, (0, 1))
    second = Move(1, (0, 0))
    assert first in game.legal_actions()
    game.apply(first)
    assert second in game.legal_actions()
    game.apply(second)
    assert game.state.unit_at((0, 0)) == 1
    game.state.validate()


def test_city_strength_is_max_of_base_and_living_garrison_melee_strength() -> None:
    low_city = replace(STANDARD_RULES, city_strength=10)
    game = Game(garrison_scenario(defender_kind=UnitKind.ARCHER, rules=low_city))
    assert game.state.city_defense_strength(0) == 15  # Archer melee, not ranged 25.
    events = game.apply(MeleeAttack(0, TargetKind.CITY, 0))
    assert events[:2] == (
        DamageEvent(0, TargetKind.CITY, 0, 37, 100, 63),
        DamageEvent(0, TargetKind.UNIT, 0, 25, 100, 75),
    )
    assert game.state.city_defense_strength(0) == 15
    assert (
        Game(
            garrison_scenario(defender_kind=UnitKind.ARCHER)
        ).state.city_defense_strength(0)
        == 25
    )
    assert Game(garrison_scenario()).state.city_defense_strength(0) == 25


def test_garrison_strength_disappears_when_it_moves_out() -> None:
    low_city = replace(STANDARD_RULES, city_strength=10)
    scenario = garrison_scenario(attacker_kind=UnitKind.ARCHER, rules=low_city)
    game = Game(scenario)
    assert game.state.city_defense_strength(0) == 20
    game.apply(EndTurn(Owner.ATTACKER))
    game.apply(Move(1, (1, 2)))
    assert game.state.city_defense_strength(0) == 10
    game.apply(EndTurn(Owner.DEFENDER))
    game.state.units.damage(1, 95)
    attack = RangedAttack(0, TargetKind.UNIT, 1)
    assert attack in game.legal_actions()
    events = game.apply(attack)
    assert DeathEvent(3, 1, (1, 2)) in events
    assert game.state.city_defense_strength(0) == 10
    assert game.state.cities.view(0).active
    game.state.validate()


def test_garrison_cannot_be_targeted_or_harmed_before_city_capture() -> None:
    scenario = ScenarioSpec(
        name="garrison-city-only-target",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 0)),
            UnitPlacement(Owner.ATTACKER, UnitKind.ARCHER, (2, 1)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (1, 1)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (1, 1)),),
    )
    game = Game(scenario)
    assert MeleeAttack(0, TargetKind.CITY, 0) in game.legal_actions()
    assert RangedAttack(1, TargetKind.CITY, 0) in game.legal_actions()
    for forbidden in (
        MeleeAttack(0, TargetKind.UNIT, 2),
        RangedAttack(1, TargetKind.UNIT, 2),
    ):
        assert forbidden not in game.legal_actions()
        before = (game.snapshot(), game.actions, game.events)
        with pytest.raises(IllegalAction, match="not_legal"):
            game.apply(forbidden)
        assert (game.snapshot(), game.actions, game.events) == before

    ranged_events = game.apply(RangedAttack(1, TargetKind.CITY, 0))
    melee_events = game.apply(MeleeAttack(0, TargetKind.CITY, 0))
    assert all(
        not (
            isinstance(event, DamageEvent)
            and event.target_kind == TargetKind.UNIT
            and event.target_id == 2
        )
        for event in (*ranged_events, *melee_events)
    )
    assert game.state.units.view(2).hp == 100
    assert game.state.units.view(2).alive
    assert game.state.cities.view(0).hp < 100
    game.state.validate()


def test_surviving_melee_attacker_captures_garrisoned_city_and_kills_garrison() -> None:
    game = Game(garrison_scenario())
    game.state.cities.damage(0, 95)
    events = game.apply(MeleeAttack(0, TargetKind.CITY, 0))
    assert events == (
        DamageEvent(0, TargetKind.CITY, 0, 5, 5, 0),
        DamageEvent(0, TargetKind.UNIT, 0, 37, 100, 63),
        DeathEvent(0, 1, (1, 1)),
        CaptureEvent(0, 0, 0, (1, 1)),
        TerminalEvent(0, Outcome.CITY_CAPTURED),
    )
    assert not game.state.units.view(1).alive
    assert game.state.unit_at((1, 1)) == 0
    assert not game.state.cities.view(0).active
    assert game.state.outcome == Outcome.CITY_CAPTURED
    game.state.validate()


def test_simultaneous_lethal_retaliation_leaves_garrison_and_city_alive() -> None:
    game = Game(garrison_scenario())
    game.state.cities.damage(0, 100)
    game.state.units.damage(0, 80)
    events = game.apply(MeleeAttack(0, TargetKind.CITY, 0))
    assert events[-1] == TerminalEvent(0, Outcome.ATTACKERS_DESTROYED)
    assert game.state.cities.view(0).active
    assert game.state.cities.view(0).hp == 0
    assert game.state.units.view(1).alive
    assert game.state.outcome == Outcome.ATTACKERS_DESTROYED
    game.state.validate()


def test_adjacent_archer_city_attack_is_ranged_and_cannot_capture() -> None:
    game = Game(garrison_scenario(attacker_kind=UnitKind.ARCHER))
    game.state.cities.damage(0, 95)
    ranged = RangedAttack(0, TargetKind.CITY, 0)
    assert ranged in game.legal_actions()
    assert MeleeAttack(0, TargetKind.CITY, 0) not in game.legal_actions()
    events = game.apply(ranged)
    assert events == (DamageEvent(0, TargetKind.CITY, 0, 5, 5, 0),)
    assert game.state.cities.view(0).active
    assert game.state.units.view(1).alive
    assert game.state.outcome is None
    game.apply(EndTurn(Owner.ATTACKER))
    game.apply(EndTurn(Owner.DEFENDER))
    assert game.state.cities.view(0).hp == 10


def test_melee_can_capture_zero_hp_garrisoned_city_after_ranged_attack() -> None:
    scenario = ScenarioSpec(
        name="ranged-then-melee-garrison",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.ARCHER, (1, 0)),
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (1, 1)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (1, 1)),),
    )
    game = Game(scenario)
    game.state.cities.damage(0, 95)
    game.apply(RangedAttack(0, TargetKind.CITY, 0))
    assert game.state.cities.view(0).hp == 0
    assert game.state.units.view(2).alive
    assert game.state.outcome is None
    events = game.apply(MeleeAttack(1, TargetKind.CITY, 0))
    assert DeathEvent(1, 2, (1, 1)) in events
    assert events[-1] == TerminalEvent(1, Outcome.CITY_CAPTURED)
    assert game.state.unit_at((1, 1)) == 1


def test_adjacent_archer_unit_attack_uses_ranged_strength_but_melee_defense() -> None:
    scenario = ScenarioSpec(
        name="adjacent-archer-unit",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 0)),
            UnitPlacement(Owner.DEFENDER, UnitKind.ARCHER, (1, 1)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (5, 5)),),
    )
    attacked = Game(scenario)
    events = attacked.apply(MeleeAttack(0, TargetKind.UNIT, 1))
    assert events[:2] == (
        DamageEvent(0, TargetKind.UNIT, 1, 37, 100, 63),
        DamageEvent(0, TargetKind.UNIT, 0, 25, 100, 75),
    )

    attacking = Game(scenario)
    attacking.apply(EndTurn(Owner.ATTACKER))
    ranged = RangedAttack(1, TargetKind.UNIT, 0)
    assert ranged in attacking.legal_actions()
    illegal_melee = MeleeAttack(1, TargetKind.UNIT, 0)
    assert illegal_melee not in attacking.legal_actions()
    before = (attacking.snapshot(), attacking.actions, attacking.events)
    with pytest.raises(IllegalAction):
        attacking.apply(illegal_melee)
    assert (attacking.snapshot(), attacking.actions, attacking.events) == before
    assert attacking.apply(ranged) == (DamageEvent(1, TargetKind.UNIT, 0, 37, 100, 63),)
    assert attacking.state.units.view(1).hp == 100


def test_archer_discovers_range_two_unit_attack() -> None:
    scenario = ScenarioSpec(
        name="defender-archer-range",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 2)),
            UnitPlacement(Owner.DEFENDER, UnitKind.ARCHER, (0, 2)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (5, 5)),),
    )
    game = Game(scenario)
    game.apply(EndTurn(Owner.ATTACKER))
    attack = RangedAttack(1, TargetKind.UNIT, 0)
    assert attack in game.legal_actions()
    assert game.apply(attack) == (DamageEvent(1, TargetKind.UNIT, 0, 37, 100, 63),)
    assert game.state.units.view(1).hp == 100
    assert game.state.units.view(1).movement_remaining == 0
    assert game.state.units.view(1).attacked


@pytest.mark.parametrize(
    "terrain,feature",
    [
        (Terrain.MOUNTAINS, Feature.NONE),
        (Terrain.HILLS, Feature.NONE),
        (Terrain.PLAINS, Feature.WOODS),
    ],
)
def test_range_two_unit_attack_obeys_line_of_sight(
    terrain: Terrain, feature: Feature
) -> None:
    game_map = HexMap(6, 6)
    source, target = (0, 2), (2, 2)
    intermediates = intermediate_tiles(game_map, source, target)
    assert intermediates
    scenario = ScenarioSpec(
        name="unit-line-of-sight",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.ARCHER, source),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, target),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (5, 5)),),
    )
    attack = RangedAttack(0, TargetKind.UNIT, 1)
    clear = Game(scenario)
    assert attack in clear.legal_actions()
    for tile in intermediates:
        game_map.set_tile(tile, terrain, feature)
    blocked = Game(
        replace(
            scenario,
            terrain=tuple(
                tuple(int(value) for value in row) for row in game_map.terrain
            ),
            features=tuple(
                tuple(int(value) for value in row) for row in game_map.features
            ),
        )
    )
    assert attack not in blocked.legal_actions()
    before = (blocked.snapshot(), blocked.actions, blocked.events)
    with pytest.raises(IllegalAction, match="not_legal"):
        blocked.apply(attack)
    assert (blocked.snapshot(), blocked.actions, blocked.events) == before


def test_unit_attack_requires_movement_and_consumes_remaining_budget() -> None:
    scenario = ScenarioSpec(
        name="unit-attack-budget",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 0)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (2, 2)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (5, 5)),),
    )
    move = Move(0, (1, 1))
    attack = MeleeAttack(0, TargetKind.UNIT, 1)
    game = Game(scenario)
    assert attack not in game.legal_actions()
    game.apply(move)
    assert game.state.units.view(0).movement_remaining == 1
    assert attack in game.legal_actions()
    game.apply(attack)
    assert game.state.units.view(0).movement_remaining == 0
    assert game.state.units.view(0).attacked
    assert attack not in game.legal_actions()
    before = (game.snapshot(), game.actions, game.events)
    with pytest.raises(IllegalAction, match="not_legal"):
        game.apply(attack)
    assert (game.snapshot(), game.actions, game.events) == before

    terrain = [[int(Terrain.PLAINS) for _ in range(6)] for _ in range(6)]
    terrain[1][1] = int(Terrain.HILLS)
    exhausted = Game(replace(scenario, terrain=tuple(tuple(row) for row in terrain)))
    exhausted.apply(move)
    assert exhausted.state.units.view(0).movement_remaining == 0
    assert attack not in exhausted.legal_actions()


def test_invalid_unit_targets_and_wrong_attack_modes_leave_game_unchanged() -> None:
    game = Game(close_combat_scenario())
    for forbidden in (
        MeleeAttack(0, TargetKind.UNIT, 0),  # Own unit.
        MeleeAttack(0, TargetKind.UNIT, 99),  # Unknown target.
        RangedAttack(0, TargetKind.UNIT, 1),  # Warrior has no ranged attack.
        MeleeAttack(1, TargetKind.UNIT, 0),  # Inactive defender.
    ):
        before = (game.snapshot(), game.actions, game.events)
        with pytest.raises(IllegalAction, match="not_legal"):
            game.apply(forbidden)
        assert (game.snapshot(), game.actions, game.events) == before


def test_simultaneous_unit_deaths_end_episode_when_last_attacker_dies() -> None:
    game = Game(close_combat_scenario())
    game.state.units.damage(0, 80)
    game.state.units.damage(1, 80)
    events = game.apply(MeleeAttack(0, TargetKind.UNIT, 1))
    assert events == (
        DamageEvent(0, TargetKind.UNIT, 1, 20, 20, 0),
        DeathEvent(0, 1, (0, 2)),
        DamageEvent(0, TargetKind.UNIT, 0, 20, 20, 0),
        DeathEvent(0, 0, (1, 2)),
        TerminalEvent(0, Outcome.ATTACKERS_DESTROYED),
    )
    assert game.state.unit_at((0, 2)) is None
    assert game.state.unit_at((1, 2)) is None
    assert game.legal_actions() == ()
    game.state.validate()


def test_ranged_unit_kill_removes_occupancy_without_retaliation() -> None:
    scenario = ScenarioSpec(
        name="unit-death-frees-tile",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.ARCHER, (0, 2)),
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 2)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (1, 2)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (5, 5)),),
    )
    game = Game(scenario)
    game.state.units.damage(2, 70)
    events = game.apply(RangedAttack(0, TargetKind.UNIT, 2))
    assert events == (
        DamageEvent(0, TargetKind.UNIT, 2, 30, 30, 0),
        DeathEvent(0, 2, (1, 2)),
    )
    assert game.state.units.view(0).hp == 100
    assert game.state.unit_at((1, 2)) is None
    assert Move(1, (1, 2)) in game.legal_actions()
    game.apply(Move(1, (1, 2)))
    assert game.state.unit_at((1, 2)) == 1
    game.state.validate()


def test_defender_phase_loss_is_immediate_without_city_or_turn_healing() -> None:
    game = Game(close_combat_scenario())
    game.state.units.damage(0, 85)
    game.state.cities.damage(0, 20)
    assert game.apply(EndTurn(Owner.ATTACKER)) == (
        HealEvent(0, TargetKind.UNIT, 0, 10, 15, 25),
        PhaseEvent(0, Owner.DEFENDER, 1),
    )
    events = game.apply(MeleeAttack(1, TargetKind.UNIT, 0))
    assert events == (
        DamageEvent(1, TargetKind.UNIT, 0, 25, 25, 0),
        DeathEvent(1, 0, (1, 2)),
        DamageEvent(1, TargetKind.UNIT, 1, 30, 100, 70),
        TerminalEvent(1, Outcome.ATTACKERS_DESTROYED),
    )
    assert game.state.turn == 1
    assert game.state.cities.view(0).hp == 80
    assert game.legal_actions() == ()
    game.state.validate()


def test_killing_last_defender_restores_passive_city_turn_timing() -> None:
    game = Game(close_combat_scenario())
    game.state.units.damage(1, 80)
    events = game.apply(MeleeAttack(0, TargetKind.UNIT, 1))
    assert DeathEvent(0, 1, (0, 2)) in events
    assert game.state.outcome is None
    game.state.cities.damage(0, 20)
    assert game.apply(EndTurn(Owner.ATTACKER)) == (
        HealEvent(1, TargetKind.CITY, 0, 10, 80, 90),
        TurnEvent(1, 1, 2),
    )
    assert game.state.active_owner == Owner.ATTACKER
    assert game.state.turn == 2
    game.state.validate()


def test_each_side_heals_only_at_its_phase_end_and_city_heals_after_defender() -> None:
    game = Game(close_combat_scenario())
    game.state.units.damage(0, 20)
    game.state.units.damage(1, 20)
    game.state.cities.damage(0, 20)
    assert game.apply(EndTurn(Owner.ATTACKER)) == (
        HealEvent(0, TargetKind.UNIT, 0, 10, 80, 90),
        PhaseEvent(0, Owner.DEFENDER, 1),
    )
    assert game.state.units.view(1).hp == 80
    assert game.state.cities.view(0).hp == 80
    assert game.apply(EndTurn(Owner.DEFENDER)) == (
        HealEvent(1, TargetKind.UNIT, 1, 10, 80, 90),
        HealEvent(1, TargetKind.CITY, 0, 10, 80, 90),
        TurnEvent(1, 1, 2),
    )
    game.state.validate()


def test_unit_combat_trace_replays_deterministically() -> None:
    games = [Game(close_combat_scenario(), seed=17) for _ in range(2)]
    trace = (
        MeleeAttack(0, TargetKind.UNIT, 1),
        EndTurn(Owner.ATTACKER),
        MeleeAttack(1, TargetKind.UNIT, 0),
        EndTurn(Owner.DEFENDER),
    )
    for game in games:
        for action in trace:
            game.apply(action)
    assert games[0].snapshot() == games[1].snapshot()
    assert games[0].actions == games[1].actions == trace
    assert games[0].events == games[1].events


def test_garrison_occupancy_rejects_second_unit_and_hostile_overlap() -> None:
    garrisoned = garrison_scenario()
    with pytest.raises(ValueError, match="duplicate unit occupancy"):
        replace(
            garrisoned,
            units=(
                *garrisoned.units,
                UnitPlacement(Owner.DEFENDER, UnitKind.ARCHER, (1, 1)),
            ),
        )
    with pytest.raises(ValueError, match="active city .* overlaps a unit"):
        replace(
            garrisoned,
            units=(UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 1)),),
        )


def test_phase_event_has_a_replay_codec() -> None:
    event = PhaseEvent(4, Owner.DEFENDER, 3)
    assert decode_event(encode_event(event)) == event


def test_random_defended_scenario_is_reproducible_and_starts_two_away() -> None:
    first = make_defended_city_scenario(83, attacker_count=6, width=8, height=5)
    second = make_defended_city_scenario(83, attacker_count=6, width=8, height=5)
    assert first == second
    assert sum(unit.owner == Owner.ATTACKER for unit in first.units) == 6
    city = first.cities[0]
    defender = next(unit for unit in first.units if unit.owner == Owner.DEFENDER)
    assert (
        HexMap(first.width, first.height).distance(city.position, defender.position)
        == 2
    )
    first.build_state().validate()
