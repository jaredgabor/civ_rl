"""SP05 generator, validation bank, and either-seat script audits."""

from __future__ import annotations

import pytest

from engine.actions import EndTurn
from engine.game import Game
from engine.types import Owner
from rl.match_env import replay_match_actions
from rl.match_scenarios import (
    DEFAULT_BANK,
    FAMILIES,
    TERRAIN_BANK,
    TERRAIN_CONFIG,
    TERRAIN_PROFILES,
    GeneratorConfig,
    build_validation_bank,
    decode_case,
    encode_case,
    generate_case,
    layout_fingerprint,
    load_validation_bank,
    paired_spec,
)
from rl.match_scripts import ScriptedMatchOpponent, ScriptStyle


@pytest.mark.parametrize("family", FAMILIES)
def test_case_generation_is_deterministic_valid_and_roundtrips(family: str) -> None:
    config = GeneratorConfig.load()
    first = generate_case(
        config, family=family, index=13, stream_seed=7, split="training"
    )
    again = generate_case(
        config, family=family, index=13, stream_seed=7, split="training"
    )
    assert encode_case(first) == encode_case(again)
    assert decode_case(encode_case(first)) == first
    assert first.fingerprint == layout_fingerprint(first.spec)
    assert 6 <= first.spec.width <= 10 and 6 <= first.spec.height <= 10
    assert 1 <= first.minimum_start_distance <= 10
    assert {unit.hp for unit in first.spec.units} == {None}
    assert paired_spec(first, Owner.DEFENDER).initiative == Owner.DEFENDER


def test_fixed_bank_is_balanced_and_training_stream_excludes_it(tmp_path) -> None:
    config = GeneratorConfig.load()
    payload, cases = load_validation_bank(DEFAULT_BANK, config)
    assert payload == build_validation_bank(config)
    assert len(cases) == config.layouts_per_family * len(FAMILIES)
    assert {case.split for case in cases} == {"validation"}
    excluded = {case.fingerprint for case in cases}
    for family in FAMILIES:
        assert sum(case.family == family for case in cases) == config.layouts_per_family
        training = generate_case(
            config,
            family=family,
            index=0,
            stream_seed=321,
            split="training",
            excluded=excluded,
        )
        assert training.fingerprint not in excluded
    damaged = tmp_path / "tampered.json"
    damaged.write_text(
        DEFAULT_BANK.read_text().replace('"version": 1', '"version": 2', 1)
    )
    with pytest.raises(ValueError, match="digest"):
        load_validation_bank(damaged, config)


def test_terrain_bank_roundtrips_and_excludes_training_layouts() -> None:
    config = GeneratorConfig.load(TERRAIN_CONFIG)
    payload, cases = load_validation_bank(TERRAIN_BANK, config)
    assert payload == build_validation_bank(config)
    assert len(cases) == len(FAMILIES) * config.layouts_per_family
    assert {case.terrain_profile for case in cases} == set(TERRAIN_PROFILES)
    excluded = {case.fingerprint for case in cases}
    for case in cases:
        assert decode_case(encode_case(case)) == case
        assert case.spec.terrain is not None
        assert case.spec.features is None
    for family in FAMILIES:
        assert sum(case.family == family for case in cases) == 24
        assert all(
            sum(
                case.family == family and case.terrain_profile == profile
                for case in cases
            )
            == 6
            for profile in TERRAIN_PROFILES
        )
        training = generate_case(
            config,
            family=family,
            index=0,
            stream_seed=321,
            split="training",
            excluded=excluded,
        )
        assert training.fingerprint not in excluded


@pytest.mark.parametrize("style", tuple(ScriptStyle))
@pytest.mark.parametrize("family", FAMILIES)
def test_scripts_choose_legal_actions_and_finish_phases(
    family: str, style: ScriptStyle
) -> None:
    case = generate_case(
        GeneratorConfig.load(), family=family, index=2, stream_seed=99, split="training"
    )
    for initiative in Owner:
        spec = paired_spec(case, initiative)
        game = Game(spec, seed=case.seed)
        scripts = {
            owner: ScriptedMatchOpponent(case.seed + int(owner), style)
            for owner in Owner
        }
        phase_actions = 0
        for _ in range(80):
            if game.result is not None:
                break
            owner = game.state.active_owner
            legal = game.legal_actions()
            action = scripts[owner].choose_action(game)
            assert action in legal
            game.apply(action)
            phase_actions += 1
            if isinstance(action, EndTurn) or game.result is not None:
                assert phase_actions <= 20
                phase_actions = 0
        assert game.actions
        replay = replay_match_actions(spec, case.seed, game.actions)
        assert replay.snapshot() == game.snapshot()
        assert replay.events == game.events


def test_heldout_cautious_parameterization_is_distinct() -> None:
    training = ScriptedMatchOpponent(5, ScriptStyle.CAUTIOUS)
    heldout = ScriptedMatchOpponent(5, ScriptStyle.CAUTIOUS, heldout=True)
    assert training.label == "cautious"
    assert heldout.label == "cautious-heldout"
    with pytest.raises(ValueError, match="only"):
        ScriptedMatchOpponent(5, ScriptStyle.AGGRESSIVE, heldout=True)
