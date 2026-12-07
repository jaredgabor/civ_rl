"""D04 defended placement, reachability, policy replay, and gate tests."""

import json

import pytest

from engine import defended_scenarios
from engine.actions import EndTurn
from engine.defended_scenarios import make_defended_city_scenario
from engine.game import Game
from engine.map import HexMap, offset_to_cube
from engine.scripted_defender import DefenderPolicy, ScriptedDefender
from engine.types import Owner, Terrain, UnitKind
from replay.record import ReplayRecord, record_game


@pytest.mark.parametrize(
    "width,height,attacker_count", [(4, 4, 3), (4, 4, 6), (6, 6, 6), (8, 5, 4)]
)
def test_generated_warrior_layouts_are_reproducible_and_reachable(
    width: int, height: int, attacker_count: int
) -> None:
    directions = set()
    for seed in range(24):
        scenario = make_defended_city_scenario(
            seed, attacker_count=attacker_count, width=width, height=height
        )
        assert scenario == make_defended_city_scenario(
            seed, attacker_count=attacker_count, width=width, height=height
        )
        assert scenario.name == (
            f"defended-city-v1-{width}x{height}-a{attacker_count}-warrior-s{seed}"
        )
        assert scenario.version == 1
        assert len(scenario.cities) == 1
        assert len(scenario.units) == attacker_count + 1
        assert sum(unit.owner == Owner.ATTACKER for unit in scenario.units) == (
            attacker_count
        )
        defenders = [unit for unit in scenario.units if unit.owner == Owner.DEFENDER]
        assert len(defenders) == 1
        assert defenders[0].kind == UnitKind.WARRIOR
        city = scenario.cities[0].position
        defender = defenders[0].position
        attackers = tuple(
            unit.position for unit in scenario.units if unit.owner == Owner.ATTACKER
        )
        game_map = HexMap(width, height)
        assert game_map.distance(city, defender) == 2
        assert len({city, defender, *attackers}) == attacker_count + 2
        assert all(
            game_map.is_passable(position) for position in (city, defender, *attackers)
        )
        assert defended_scenarios._placement_reachable(
            game_map, city, defender, attackers
        )
        assert all(
            game_map.terrain_at((row, col)) == Terrain.PLAINS
            for row in range(height)
            for col in range(width)
        )
        city_cube, defender_cube = offset_to_cube(*city), offset_to_cube(*defender)
        directions.add(tuple(d - c for c, d in zip(city_cube, defender_cube)))
        scenario.build_state(seed=seed).validate()
    assert len(directions) >= 4


def test_scenario_id_distinguishes_configurations_and_archer_is_gated() -> None:
    standard = make_defended_city_scenario(11)
    larger = make_defended_city_scenario(11, width=8, height=5)
    more_attackers = make_defended_city_scenario(11, attacker_count=6)
    assert len({standard.name, larger.name, more_attackers.name}) == 3
    with pytest.raises(ValueError, match="warrior-stage gate"):
        make_defended_city_scenario(11, defender_kind=UnitKind.ARCHER)
    archer = make_defended_city_scenario(
        11, defender_kind=UnitKind.ARCHER, allow_archer=True
    )
    assert archer.name != standard.name
    assert archer.units[-1].kind == UnitKind.ARCHER
    assert archer.units[-1].position == standard.units[-1].position
    archer.build_state(seed=11).validate()


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
        ({"attacker_count": 2}, "attacker_count"),
        ({"attacker_count": 7}, "attacker_count"),
        ({"width": 3}, "width"),
        ({"height": 3}, "height"),
        ({"defender_kind": UnitKind.SLINGER}, "defender_kind"),
        ({"allow_archer": 1}, "allow_archer"),
    ],
)
def test_invalid_generation_requests_are_rejected(kwargs: dict, expected: str) -> None:
    seed = kwargs.get("seed", 0)
    options = {key: value for key, value in kwargs.items() if key != "seed"}
    with pytest.raises(ValueError, match=expected):
        make_defended_city_scenario(seed, **options)


def test_unreachable_layout_is_rejected_and_generator_resamples(monkeypatch) -> None:
    game_map = HexMap(6, 6)
    city, defender = (2, 2), (0, 2)
    blockers = tuple(game_map.get_neighbors(*city))
    assert not defended_scenarios._placement_reachable(
        game_map, city, defender, blockers
    )

    actual = defended_scenarios._placement_reachable
    calls = 0

    def reject_first_two(*args):
        nonlocal calls
        calls += 1
        return calls > 2 and actual(*args)

    monkeypatch.setattr(defended_scenarios, "_placement_reachable", reject_first_two)
    scenario = make_defended_city_scenario(12)
    assert calls >= 3
    scenario.build_state(seed=12).validate()

    monkeypatch.setattr(defended_scenarios, "_placement_reachable", lambda *_: False)
    monkeypatch.setattr(defended_scenarios, "MAX_PLACEMENT_ATTEMPTS", 3)
    with pytest.raises(ValueError, match="could not place a reachable defended city"):
        make_defended_city_scenario(12)


@pytest.mark.parametrize("policy", tuple(DefenderPolicy))
def test_generated_engine_only_policy_phase_round_trips_as_replay(policy) -> None:
    seed = 37
    scenario = make_defended_city_scenario(seed, attacker_count=4)
    game = Game(scenario, seed=seed)
    game.apply(EndTurn(Owner.ATTACKER))
    controller = ScriptedDefender(seed, policy)
    phase = controller.run_phase(game)
    assert (phase.seed, phase.policy) == (seed, policy)
    assert phase.actions == controller.actions
    assert phase.actions
    assert game.state.active_owner == Owner.ATTACKER or game.state.outcome is not None
    record = record_game(game)
    loaded = ReplayRecord.from_dict(json.loads(json.dumps(record.to_dict())))
    replayed = loaded.verify()
    assert replayed.snapshot() == game.snapshot()
    assert replayed.events == game.events
