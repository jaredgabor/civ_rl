"""D09/D10 distance, roster, and terminal reward contracts."""

from dataclasses import replace

import pytest

from engine.actions import EndTurn
from engine.scenarios import make_initial_siege
from engine.types import Outcome, Owner, Terrain
from rl.approach import approach_progress
from rl.config import AgentConfig
from rl.rewards import potential, reward_parameters, terminal_score, transition_reward
from rl.tactical_scenarios import TacticalEnv, generate_tactical_suite


def test_approach_uses_every_original_unit_and_a_designated_city() -> None:
    opening = make_initial_siege().snapshot()
    config = AgentConfig(reward_preset="turn-distance-v1")
    near = replace(opening.units[0], position=(3, 2))
    progressed = replace(opening, units=(near, *opening.units[1:]))
    assert approach_progress(progressed) > approach_progress(opening)
    assert potential(progressed, config) > potential(opening, config)
    dead = replace(near, hp=0, alive=False)
    lost = replace(progressed, units=(dead, *progressed.units[1:]))
    assert approach_progress(lost) < approach_progress(progressed)

    second = replace(opening.cities[0], id=1, position=(0, 0), hp=100)
    two = replace(opening, cities=(*opening.cities, second))
    assert approach_progress(two) >= approach_progress(opening)
    assert approach_progress(two, objective_city_id=0) == approach_progress(opening)
    assert approach_progress(two, objective_city_id=1) < approach_progress(two)
    with pytest.raises(ValueError, match="designated"):
        potential(two, config, objective_city_id=99)


def test_unreachable_approach_and_terminal_potential() -> None:
    opening = make_initial_siege().snapshot()
    mountains = tuple(
        tuple(int(Terrain.MOUNTAINS) if row == 2 else cell for cell in line)
        for row, line in enumerate(opening.terrain)
    )
    isolated = replace(opening, terrain=mountains)
    # An unreachable attacker contributes zero; other living roster slots remain.
    assert approach_progress(isolated) <= approach_progress(opening)
    config = AgentConfig(reward_preset="turn-distance-v1")
    assert potential(replace(opening, outcome=Outcome.TURN_LIMIT), config) == 0


def test_distance_potential_telescope_and_old_preset_is_unchanged() -> None:
    opening = make_initial_siege().snapshot()
    moved = replace(
        opening,
        units=(replace(opening.units[0], position=(3, 2)), *opening.units[1:]),
    )
    returned = opening
    terminal = replace(opening, outcome=Outcome.TURN_LIMIT)
    config = AgentConfig(reward_preset="turn-distance-v1")
    states = (opening, moved, returned, terminal)
    shaping = [
        transition_reward(
            states[index], states[index + 1], config, action_count=index + 1
        ).shaping
        for index in range(3)
    ]
    discounted = sum(config.gamma**index * value for index, value in enumerate(shaping))
    assert discounted == pytest.approx(-potential(opening, config))
    assert potential(opening, AgentConfig()) == 0
    assert "reward_contract_version" not in reward_parameters(AgentConfig())


def test_unit_reward_priority_and_no_repeatable_kill_payment() -> None:
    opening = make_initial_siege().snapshot()
    defender = replace(opening.units[0], owner=Owner.DEFENDER, id=3)
    setup = replace(opening, units=(*opening.units, defender))
    injured = replace(setup.units[1], hp=30)
    wounded = replace(setup, units=(setup.units[0], injured, *setup.units[2:]))
    defeated = replace(defender, hp=0, alive=False)
    killed = replace(wounded, units=(*wounded.units[:-1], defeated))
    config = AgentConfig(reward_preset="turn-units-v1")
    assert potential(wounded, config) < potential(setup, config)
    assert potential(killed, config) > potential(wounded, config)
    assert potential(killed, config) - potential(wounded, config) == pytest.approx(
        0.04 / 1
    )
    captured = replace(killed, outcome=Outcome.CITY_CAPTURED, turn=20)
    failed = replace(killed, outcome=Outcome.TURN_LIMIT, turn=20)
    assert terminal_score(captured, 10, config) > terminal_score(failed, 10, config)
    earlier = replace(captured, turn=19, units=setup.units)
    assert terminal_score(earlier, 10, config) > terminal_score(captured, 10, config)
    assert potential(captured, config) == 0


def test_combined_reward_and_fixed_roster_requirement() -> None:
    opening = make_initial_siege().snapshot()
    combined = AgentConfig(reward_preset="turn-tactics-v1")
    assert reward_parameters(combined)["reward_contract_version"] == 5
    assert potential(opening, combined) > potential(
        opening, AgentConfig(reward_preset="turn-distance-v1")
    )
    extra = replace(opening.units[0], id=3)
    with pytest.raises(ValueError, match="fixed episode roster"):
        transition_reward(
            opening,
            replace(opening, units=(*opening.units, extra)),
            combined,
            action_count=1,
        )


def test_terminal_breakdowns_keep_capture_primary_even_after_casualties() -> None:
    opening = make_initial_siege().snapshot()
    defender = replace(opening.units[0], owner=Owner.DEFENDER, id=3)
    before = replace(opening, units=(*opening.units, defender))
    dead_friend = replace(before.units[0], hp=0, alive=False)
    dead_enemy = replace(defender, hp=0, alive=False)
    damaged_city = replace(before.cities[0], hp=20)
    killed = replace(before, units=(*before.units[:-1], dead_enemy))
    captures = (
        replace(killed, outcome=Outcome.CITY_CAPTURED, turn=10),
        replace(
            before,
            units=(dead_friend, *before.units[1:-1], dead_enemy),
            outcome=Outcome.CITY_CAPTURED,
            turn=10,
        ),
    )
    timeout = replace(
        killed,
        outcome=Outcome.TURN_LIMIT,
        turn=before.turn_limit,
        cities=(damaged_city,),
    )
    mutual = replace(
        before,
        units=(dead_friend, *before.units[1:-1], dead_enemy),
        outcome=Outcome.TURN_LIMIT,
        turn=before.turn_limit,
        cities=(damaged_city,),
    )
    wiped = replace(
        before,
        units=tuple(
            replace(unit, hp=0, alive=False) if unit.owner == Owner.ATTACKER else unit
            for unit in before.units
        ),
        outcome=Outcome.ATTACKERS_DESTROYED,
    )
    for preset in ("turn-units-v1", "turn-tactics-v1"):
        config = AgentConfig(reward_preset=preset)
        results = [
            transition_reward(before, state, config, action_count=8)
            for state in (*captures, timeout, mutual, wiped)
        ]
        assert all(result.potential_after == 0 for result in results)
        assert results[0].outcome_score > results[1].outcome_score
        assert results[1].outcome_score > results[2].outcome_score
        assert results[2].outcome_score > results[3].outcome_score
        assert results[3].outcome_score > results[4].outcome_score
        # One defender death is paid once, even when capture destroys a garrison.
        assert results[1].outcome_score - terminal_score(
            replace(captures[1], units=(*captures[1].units[:-1], defender)), 8, config
        ) == pytest.approx(0.01)


def test_healing_and_damage_cycles_cannot_farm_shaping() -> None:
    opening = make_initial_siege().snapshot()
    injured = replace(
        opening, units=(replace(opening.units[0], hp=40), *opening.units[1:])
    )
    config = AgentConfig(reward_preset="turn-units-v1")
    sequence = (injured, opening, injured)
    rewards = [
        transition_reward(
            sequence[index], sequence[index + 1], config, action_count=index + 1
        )
        for index in range(2)
    ]
    discounted = rewards[0].shaping + config.gamma * rewards[1].shaping
    assert discounted == pytest.approx(
        (config.gamma**2 - 1) * potential(injured, config)
    )
    assert discounted < 0


def test_scripted_defender_actions_are_in_attacker_transition_reward() -> None:
    suite = generate_tactical_suite(25)
    case = next(
        case
        for case in suite.for_split("validation")
        if case.tactic == "concentrate_defender"
    )
    config = AgentConfig(reward_preset="turn-tactics-v1")
    env = TacticalEnv(suite, split="validation", config=config)
    try:
        env.reset(options={"case_id": case.case_id})
        before = env.game.snapshot()
        action = EndTurn(Owner.ATTACKER)
        assert action in env.candidate_snapshot.actions
        _, reward, _, _, info = env.step(env.candidate_snapshot.actions.index(action))
        after = env.game.snapshot()
        expected = transition_reward(
            before, after, config, action_count=1, rules=case.spec.rules
        )
        assert reward == pytest.approx(expected.total)
        assert info["shaping_reward"] == pytest.approx(expected.shaping)
        assert after.units != before.units
    finally:
        env.close()
