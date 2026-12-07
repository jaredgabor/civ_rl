"""D11 tactical starts are reproducible, replayable, and usable by the policy."""

import json
from dataclasses import replace

import numpy as np
import pytest

from engine.actions import EndTurn
from engine.game import Game
from engine.map import HexMap
from engine.scenarios import CityPlacement, ScenarioSpec, UnitPlacement
from engine.scripted_defender import DefenderPolicy
from engine.types import Outcome, Owner, UnitKind
from replay.codec import decode_scenario, encode_scenario
from replay.record import record_game
from rl.config import AgentConfig
from rl.tactical_scenarios import (
    TacticalEnv,
    TacticalSuite,
    _witness,
    generate_balanced_tactical_suite,
    generate_expanded_tactical_suite,
    generate_tactical_suite,
)


def test_injured_opening_is_versioned_and_replayable() -> None:
    spec = ScenarioSpec(
        name="injured-opening",
        version=2,
        width=4,
        height=4,
        units=(UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 1), 70),),
        cities=(CityPlacement(Owner.DEFENDER, (1, 2), 20),),
    )
    assert encode_scenario(decode_scenario(encode_scenario(spec))) == encode_scenario(
        spec
    )
    game = Game(spec, seed=5)
    assert game.snapshot().units[0].hp == 70
    assert game.snapshot().cities[0].hp == 20
    assert record_game(game).verify().snapshot() == game.snapshot()
    with pytest.raises(ValueError, match="version 2"):
        ScenarioSpec(
            name="old-injured",
            version=1,
            width=4,
            height=4,
            units=(UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (1, 1), 70),),
            cities=(CityPlacement(Owner.DEFENDER, (1, 2)),),
        )


def test_suite_has_disjoint_diagnostics_and_verified_witnesses(tmp_path) -> None:
    suite = generate_tactical_suite(seed=22)
    assert len(suite.for_split("train")) == 24
    assert len(suite.for_split("validation")) == 4
    assert {case.tactic for case in suite.for_split("validation")} == {
        "finish",
        "heal",
        "concentrate_city",
        "concentrate_defender",
    }
    assert all(case.spec.cities[0].hp is not None for case in suite.cases)
    assert (
        len({(case.spec.width, case.spec.height) for case in suite.for_split("train")})
        >= 2
    )
    assert {
        (case.spec.width, case.spec.height) for case in suite.for_split("validation")
    } == {(7, 7)}
    assert {
        case.spec.cities[0].position for case in suite.for_split("train")
    }.isdisjoint(
        {case.spec.cities[0].position for case in suite.for_split("validation")}
    )
    path = suite.save(tmp_path / "suite.json")
    assert TacticalSuite.load(path).digest == suite.digest
    old = replace(suite, version=1)
    assert (
        TacticalSuite.load(old.save(tmp_path / "old-suite.json")).digest == old.digest
    )
    corrupted = json.loads(path.read_text())
    corrupted["cases"][0]["witness_digest"] = "0" * 64
    path.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="digest differs"):
        TacticalSuite.load(path)


def test_entity_environment_can_play_each_diagnostic_witness() -> None:
    suite = generate_tactical_suite(seed=23)
    env = TacticalEnv(
        suite,
        split="validation",
        config=AgentConfig(reward_preset="turn-tactics-v1"),
    )
    try:
        for case in suite.for_split("validation"):
            observation, info = env.reset(
                seed=case.engine_seed, options={"case_id": case.case_id}
            )
            assert info["tactical_case_id"] == case.case_id
            assert env.observation_space.contains(observation)
            for action in case.witness:
                candidates = env.candidate_snapshot.actions
                assert action in candidates
                observation, _, done, truncated, info = env.step(
                    candidates.index(action)
                )
                assert not truncated and not info["invalid_action"]
            assert done and info["outcome"] == Outcome.CITY_CAPTURED.value
    finally:
        env.close()


def test_training_reset_draws_only_training_cases() -> None:
    suite = generate_tactical_suite(seed=24)
    env = TacticalEnv(suite, split="train")
    try:
        pool = suite.for_split("train")
        rng = np.random.default_rng(29)
        for index in range(8):
            _, info = env.reset(seed=29 if index == 0 else None)
            assert suite.find(info["tactical_case_id"], "train").split == "train"
            assert (
                info["tactical_case_id"] == pool[int(rng.integers(len(pool)))].case_id
            )
        with pytest.raises(ValueError, match="cannot select"):
            env.reset(options={"case_id": suite.for_split("validation")[0].case_id})
    finally:
        env.close()


def test_concentrate_defender_mix_is_seeded_per_episode() -> None:
    suite = generate_tactical_suite(seed=24)
    case = next(
        case
        for case in suite.for_split("train")
        if case.tactic == "concentrate_defender"
    )
    env = TacticalEnv(
        suite,
        split="train",
        tactic="concentrate_defender",
        healing_defender_probability=0.67,
        allow_fixed_train_case=True,
    )
    expected_rng = np.random.default_rng(42)
    try:
        for index in range(12):
            _, info = env.reset(
                seed=42 if index == 0 else None,
                options={"case_id": case.case_id},
            )
            expected = (
                DefenderPolicy.HEAL_UNTIL_FULL
                if expected_rng.random() < 0.67
                else DefenderPolicy.AGGRESSIVE
            )
            assert info["defender_policy"] == expected.value
        with pytest.raises(ValueError, match="healing defender mix"):
            TacticalEnv(suite, split="validation", healing_defender_probability=0.67)
    finally:
        env.close()


def test_healing_defender_override_changes_validation_response() -> None:
    suite = generate_tactical_suite(seed=25)
    case = next(
        case
        for case in suite.for_split("validation")
        if case.tactic == "concentrate_defender"
    )
    env = TacticalEnv(
        suite,
        split="validation",
        tactic="concentrate_defender",
        defender_policy_override=DefenderPolicy.HEAL_UNTIL_FULL,
    )
    try:
        _, info = env.reset(options={"case_id": case.case_id})
        assert info["defender_policy"] == DefenderPolicy.HEAL_UNTIL_FULL.value
        before = env.game.state.units.view(2).hp
        action = EndTurn(Owner.ATTACKER)
        index = env.candidate_snapshot.actions.index(action)
        env.step(index)
        assert env.game.state.units.view(2).hp == before + 10
        assert env.game.state.units.view(0).hp > case.spec.units[0].hp
    finally:
        env.close()


def test_expanded_suite_retains_d11_and_rotates_200_cases(tmp_path) -> None:
    original = generate_tactical_suite(seed=20261022)
    expanded = generate_expanded_tactical_suite(original, seed=71)
    again = generate_expanded_tactical_suite(original, seed=71)
    assert expanded.digest == again.digest
    assert expanded.source_suite_digest == original.digest
    assert len(expanded.cases) == 200
    assert len(expanded.for_split("train")) == 196
    assert len(expanded.for_split("validation")) == 4
    assert [case.to_dict() for case in expanded.cases[:28]] == [
        case.to_dict() for case in original.cases
    ]
    for tactic in ("finish", "heal", "concentrate_city", "concentrate_defender"):
        added = [case for case in expanded.cases[28:] if case.tactic == tactic]
        assert len(added) == 43
        assert {(case.spec.width, case.spec.height) for case in added} == {
            (width, height) for width in range(6, 11) for height in range(6, 11)
        }
        directions = set()
        for case in added:
            assert case.witness is None and case.witness_digest is None
            template = original.find(case.template_case_id, "train")
            assert [unit.hp for unit in case.spec.units] == [
                unit.hp for unit in template.spec.units
            ]
            assert case.spec.cities[0].hp == template.spec.cities[0].hp
            city = case.spec.cities[0].position
            board = HexMap(case.spec.width, case.spec.height)
            assert 0 < city[0] < case.spec.height - 1
            assert 0 < city[1] < case.spec.width - 1
            units = case.spec.units
            anchor = (
                units[2].position
                if tactic == "concentrate_defender"
                else units[0].position
            )
            direction = board.get_neighbors(*city).index(anchor)
            if direction not in directions:
                _witness(case.spec, tactic, case.engine_seed)
            directions.add(direction)
            if tactic == "concentrate_defender":
                assert all(
                    board.are_neighbors(unit.position, city)
                    and board.are_neighbors(unit.position, units[2].position)
                    for unit in units[:2]
                )
            if tactic == "concentrate_city":
                assert all(
                    board.are_neighbors(unit.position, city) for unit in units[:3]
                )
                assert any(
                    board.are_neighbors(units[3].position, unit.position)
                    for unit in units[:3]
                )
        assert directions == set(range(6))
    path = expanded.save(tmp_path / "expanded.json")
    assert TacticalSuite.load(path).digest == expanded.digest
    assert all(
        "witness" not in case for case in json.loads(path.read_text())["cases"][28:]
    )


def test_balanced_suite_retains_200_cases_and_stratifies_new_cases(tmp_path) -> None:
    original = generate_tactical_suite(seed=20261022)
    expanded = generate_expanded_tactical_suite(original, seed=20261023)
    balanced = generate_balanced_tactical_suite(expanded, seed=20261024)
    assert (
        balanced.digest
        == generate_balanced_tactical_suite(expanded, seed=20261024).digest
    )
    assert balanced.source_suite_digest == expanded.digest
    assert len(balanced.cases) == 400
    assert [case.to_dict() for case in balanced.cases[:200]] == [
        case.to_dict() for case in expanded.cases
    ]
    assert len(balanced.for_split("train")) == 240
    assert len(balanced.for_split("validation")) == 80
    assert len(balanced.for_split("test")) == 80
    for tactic in ("finish", "heal", "concentrate_city", "concentrate_defender"):
        added = [case for case in balanced.cases[200:] if case.tactic == tactic]
        assert len(added) == 50
        assert {(case.spec.width, case.spec.height) for case in added} == {
            (width, height) for width in range(6, 11) for height in range(6, 11)
        }
        for split, count in (("train", 60), ("validation", 20), ("test", 20)):
            assert (
                sum(
                    case.tactic == tactic and case.split == split
                    for case in balanced.cases
                )
                == count
            )
            directions = set()
            for case in added:
                if case.split != split:
                    continue
                assert case.witness is None
                template = expanded.find(case.template_case_id, "train")
                assert [unit.hp for unit in case.spec.units] == [
                    unit.hp for unit in template.spec.units
                ]
                assert case.spec.cities[0].hp == template.spec.cities[0].hp
                board = HexMap(case.spec.width, case.spec.height)
                city = case.spec.cities[0].position
                anchor = (
                    case.spec.units[2].position
                    if tactic == "concentrate_defender"
                    else case.spec.units[0].position
                )
                directions.add(board.get_neighbors(*city).index(anchor))
            assert directions == set(range(6))
    loaded = TacticalSuite.load(balanced.save(tmp_path / "balanced.json"))
    assert loaded.digest == balanced.digest
    env = TacticalEnv(loaded, split="test")
    try:
        case = loaded.for_split("test")[0]
        _, info = env.reset(options={"case_id": case.case_id})
        assert info["tactical_split"] == "test"
        with pytest.raises(ValueError, match="unknown tactical case"):
            env.reset(options={"case_id": loaded.for_split("train")[0].case_id})
    finally:
        env.close()
    heal_env = TacticalEnv(loaded, split="train", tactic="heal")
    try:
        for index in range(12):
            _, info = heal_env.reset(seed=42 if index == 0 else None)
            assert info["tactical_tactic"] == "heal"
            assert info["tactical_split"] == "train"
    finally:
        heal_env.close()
    heal_validation = TacticalEnv(loaded, split="validation", tactic="heal")
    try:
        case = next(
            case for case in loaded.for_split("validation") if case.tactic == "heal"
        )
        _, info = heal_validation.reset(options={"case_id": case.case_id})
        assert info["tactical_tactic"] == "heal"
        wrong = next(
            case for case in loaded.for_split("validation") if case.tactic == "finish"
        )
        with pytest.raises(ValueError, match="different tactic"):
            heal_validation.reset(options={"case_id": wrong.case_id})
    finally:
        heal_validation.close()
