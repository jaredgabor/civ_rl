"""General-match objectives, symmetric turns, and versioned combat rules."""

import pytest

from engine.actions import EndTurn, IllegalAction, MeleeAttack, Move
from engine.game import Game
from engine.matches import (
    MatchReason,
    MatchSpec,
    ObjectiveKind,
    TeamObjective,
)
from engine.rules import GENERAL_MATCH_RULES
from engine.scenarios import CityPlacement, UnitPlacement
from engine.types import Outcome, Owner, TargetKind, UnitKind
from replay.codec import decode_rules, decode_snapshot, encode_rules, encode_snapshot


def objectives(
    attacker: ObjectiveKind,
    defender: ObjectiveKind,
    attacker_city: int | None = None,
    defender_city: int | None = None,
) -> tuple[TeamObjective, TeamObjective]:
    return TeamObjective(attacker, attacker_city), TeamObjective(
        defender, defender_city
    )


def match(
    *,
    objectives_pair=None,
    units=None,
    cities=(),
    initiative=Owner.ATTACKER,
    turn_limit=2,
    rules=GENERAL_MATCH_RULES,
) -> MatchSpec:
    return MatchSpec(
        name="small-match",
        version=1,
        width=5,
        height=5,
        units=units
        or (
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (2, 2)),
        ),
        cities=cities,
        objectives=objectives_pair
        or objectives(ObjectiveKind.ELIMINATE, ObjectiveKind.ELIMINATE),
        initiative=initiative,
        turn_limit=turn_limit,
        rules=rules,
    )


def test_city_free_elimination_and_defender_initiative() -> None:
    game = Game(match(initiative=Owner.DEFENDER), seed=17)
    assert game.state.active_owner == Owner.DEFENDER
    assert game.snapshot() == Game(match(initiative=Owner.DEFENDER), seed=17).snapshot()
    game.apply(EndTurn(Owner.DEFENDER))
    assert game.state.active_owner == Owner.ATTACKER
    assert game.state.turn == 1
    game.apply(EndTurn(Owner.ATTACKER))
    assert game.state.active_owner == Owner.DEFENDER
    assert game.state.turn == 2
    game.apply(EndTurn(Owner.DEFENDER))
    events = game.apply(EndTurn(Owner.ATTACKER))
    assert game.result.winner is None
    assert game.result.reason == MatchReason.DEADLINE
    assert game.state.outcome == Outcome.DRAW
    assert events[-1].outcome == Outcome.DRAW
    assert game.legal_actions() == ()


def test_survival_and_city_defense_deadlines() -> None:
    survival = Game(
        match(
            objectives_pair=objectives(ObjectiveKind.ELIMINATE, ObjectiveKind.SURVIVE),
            turn_limit=1,
        )
    )
    survival.end_turn()
    survival.end_turn()
    assert survival.result.winner == Owner.DEFENDER
    assert survival.result.reason == MatchReason.SURVIVAL

    defense = Game(
        match(
            objectives_pair=objectives(
                ObjectiveKind.CAPTURE_CITY, ObjectiveKind.DEFEND_CITY, 0, 0
            ),
            cities=(CityPlacement(Owner.DEFENDER, (3, 3)),),
            turn_limit=1,
        )
    )
    defense.end_turn()
    defense.end_turn()
    assert defense.result.winner == Owner.DEFENDER
    assert defense.result.reason == MatchReason.DEFENSE


def test_mutual_lethal_unit_attack_keeps_target_at_one_hp() -> None:
    game = Game(
        match(
            units=(
                UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1), hp=20),
                UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (2, 2), hp=20),
            )
        )
    )
    game.apply(MeleeAttack(0, TargetKind.UNIT, 1))
    assert game.state.units.view(0).hp == 0
    assert game.state.units.view(1).hp == 1
    assert game.result.winner == Owner.DEFENDER
    assert game.result.reason == MatchReason.ELIMINATION


def test_mutual_lethal_city_attack_keeps_city_alive() -> None:
    game = Game(
        match(
            objectives_pair=objectives(
                ObjectiveKind.CAPTURE_CITY, ObjectiveKind.DEFEND_CITY, 0, 0
            ),
            units=(
                UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1), hp=20),
                UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (4, 4)),
            ),
            cities=(CityPlacement(Owner.DEFENDER, (2, 2), hp=20),),
        )
    )
    game.apply(MeleeAttack(0, TargetKind.CITY, 0))
    assert game.state.cities.view(0).hp == 1
    assert game.state.cities.view(0).active
    assert game.result.winner == Owner.DEFENDER
    assert game.result.reason == MatchReason.ELIMINATION


def test_fortification_applies_to_defense_and_clears_on_action() -> None:
    spec = match()
    game = Game(spec)
    game.end_turn()
    assert game.state.units.view(0).fortified
    game.end_turn()
    assert game.state.units.view(0).fortified
    assert game.state.units.view(1).fortified
    game.apply(MeleeAttack(0, TargetKind.UNIT, 1))
    assert not game.state.units.view(0).fortified
    assert game.state.units.view(1).fortified

    unfortified = Game(spec)
    unfortified.apply(MeleeAttack(0, TargetKind.UNIT, 1))
    assert game.state.units.view(1).hp > unfortified.state.units.view(1).hp

    mover = Game(
        match(
            units=(
                UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 0)),
                UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (4, 4)),
            )
        )
    )
    mover.end_turn()
    mover.end_turn()
    assert mover.state.units.view(0).fortified
    destination = next(
        action.destination
        for action in mover.legal_actions()
        if isinstance(action, Move)
    )
    mover.apply(Move(0, destination))
    assert not mover.state.units.view(0).fortified


def test_two_city_capture_from_defender_seat_and_garrison() -> None:
    game = Game(
        match(
            objectives_pair=objectives(
                ObjectiveKind.CAPTURE_CITY, ObjectiveKind.CAPTURE_CITY, 1, 0
            ),
            units=(
                UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (0, 0)),
                UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (2, 1)),
                UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 2)),
            ),
            cities=(
                CityPlacement(Owner.ATTACKER, (2, 2), hp=1),
                CityPlacement(Owner.DEFENDER, (4, 4)),
            ),
            initiative=Owner.DEFENDER,
        )
    )
    attack = MeleeAttack(1, TargetKind.CITY, 0)
    assert attack in game.legal_actions()
    game.apply(attack)
    assert game.result.winner == Owner.DEFENDER
    assert game.result.reason == MatchReason.CAPTURE
    assert game.state.units.view(2).hp == 0
    assert game.state.units.view(1).position == (2, 2)
    assert game.state.cities.view(0).active is False


def test_city_defense_continues_with_no_defender_units() -> None:
    game = Game(
        match(
            objectives_pair=objectives(
                ObjectiveKind.CAPTURE_CITY, ObjectiveKind.DEFEND_CITY, 0, 0
            ),
            units=(
                UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1)),
                UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (2, 2), hp=1),
            ),
            cities=(CityPlacement(Owner.DEFENDER, (3, 1), hp=1),),
        )
    )
    game.apply(MeleeAttack(0, TargetKind.UNIT, 1))
    assert game.result is None
    game.end_turn()
    assert game.legal_actions() == (EndTurn(Owner.DEFENDER),)
    game.end_turn()
    game.apply(MeleeAttack(0, TargetKind.CITY, 0))
    assert game.result.winner == Owner.ATTACKER
    assert game.result.reason == MatchReason.CAPTURE


def test_both_cities_heal_once_per_round_and_invalid_action_is_atomic() -> None:
    game = Game(
        match(
            objectives_pair=objectives(
                ObjectiveKind.CAPTURE_CITY, ObjectiveKind.CAPTURE_CITY, 1, 0
            ),
            units=(
                UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (0, 0)),
                UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (4, 4)),
            ),
            cities=(
                CityPlacement(Owner.ATTACKER, (1, 1), hp=50),
                CityPlacement(Owner.DEFENDER, (3, 3), hp=60),
            ),
        )
    )
    before = game.snapshot()
    with pytest.raises(IllegalAction):
        game.apply(MeleeAttack(1, TargetKind.CITY, 0))
    assert game.snapshot() == before
    game.end_turn()
    assert [city.hp for city in game.snapshot().cities] == [50, 60]
    game.end_turn()
    assert [city.hp for city in game.snapshot().cities] == [60, 70]


def test_objective_contract_and_codec_round_trip() -> None:
    with pytest.raises(ValueError, match="unsupported objective pairing"):
        match(objectives_pair=objectives(ObjectiveKind.SURVIVE, ObjectiveKind.SURVIVE))
    with pytest.raises(ValueError, match="city race needs two cities"):
        match(
            objectives_pair=objectives(
                ObjectiveKind.CAPTURE_CITY, ObjectiveKind.CAPTURE_CITY, 0, 0
            )
        )
    assert decode_rules(encode_rules(GENERAL_MATCH_RULES)) == GENERAL_MATCH_RULES
    game = Game(match(turn_limit=1))
    game.end_turn()
    game.end_turn()
    assert decode_snapshot(encode_snapshot(game.snapshot())) == game.snapshot()
