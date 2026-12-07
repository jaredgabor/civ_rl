"""EA08 variable-size scenario generation and witness checks."""

import json
from copy import deepcopy

import pytest

from engine.types import Outcome
from rl.ea08_scenario_suite import (
    DEFAULT_REQUESTS,
    INTERPOLATION_SHAPES,
    TRAIN_SHAPES,
    CaseRequest,
    generate_suite,
    load_suite,
    main,
    save_proposal,
    suite_digest,
    validate_suite,
    verify_scenario_win,
    verify_witnesses,
)
from rl.entity_env import EntityCivSiegeEnv

SMALL_REQUESTS = (
    CaseRequest("train", "training", 5, 5, 2),
    CaseRequest("train", "training", 8, 7, 6),
    CaseRequest("validation", "layout_generalization", 6, 6, 3),
    CaseRequest("validation", "size_interpolation", 5, 7, 4),
    CaseRequest("test", "board_extrapolation", 9, 9, 3),
    CaseRequest("test", "joint_extrapolation", 12, 12, 20),
)


@pytest.fixture(scope="module")
def small_suite():
    return generate_suite(seed=29, requests=SMALL_REQUESTS)


def test_default_matrix_separates_training_interpolation_and_extrapolation() -> None:
    train = [row for row in DEFAULT_REQUESTS if row.split == "train"]
    validation = [row for row in DEFAULT_REQUESTS if row.split == "validation"]
    test = [row for row in DEFAULT_REQUESTS if row.split == "test"]
    assert len(train) == 50
    assert {(row.width, row.height) for row in train} == set(TRAIN_SHAPES)
    assert {row.unit_count for row in train} == set(range(2, 7))
    assert set(INTERPOLATION_SHAPES).isdisjoint(TRAIN_SHAPES)
    assert {row.category for row in validation} == {
        "layout_generalization",
        "size_interpolation",
    }
    assert {row.category for row in test} == {
        "board_extrapolation",
        "roster_extrapolation",
        "joint_extrapolation",
    }


def test_generation_is_repeatable_and_every_witness_replays(small_suite) -> None:
    payload, witnesses, audit = small_suite
    repeated = generate_suite(seed=29, requests=SMALL_REQUESTS)
    assert repeated == small_suite
    scenarios = validate_suite(payload)
    assert len(scenarios) == len(SMALL_REQUESTS)
    assert payload["digest"] == witnesses["suite_digest"] == audit["suite_digest"]
    assert verify_witnesses(payload, scenarios, witnesses) == witnesses
    for row in scenarios:
        game = verify_scenario_win(row.scenario())
        assert game.state.outcome == Outcome.CITY_CAPTURED
        assert len(game.actions) <= 1_000
        env = EntityCivSiegeEnv(scenario=row.scenario())
        try:
            observation, _ = env.reset(seed=0)
            assert env.observation_space.contains(observation)
            assert env.candidate_snapshot.candidate_count <= 256
        finally:
            env.close()


def test_saved_suite_loads_and_tampering_fails_closed(
    small_suite, tmp_path, capsys
) -> None:
    payload, witnesses, audit = small_suite
    directory = save_proposal(tmp_path / "proposal", payload, witnesses, audit)
    loaded, scenarios = load_suite(directory / "suite.json")
    assert loaded == payload
    assert verify_witnesses(
        loaded,
        scenarios,
        json.loads((directory / "witnesses.json").read_text()),
    )
    assert main(["--verify", str(directory / "suite.json")]) == 0
    assert '"witnesses_verified": 6' in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        save_proposal(directory, payload, witnesses, audit)

    changed = deepcopy(payload)
    changed["scenarios"][0]["category"] = "layout_generalization"
    changed["digest"] = suite_digest(
        {key: value for key, value in changed.items() if key != "digest"}
    )
    with pytest.raises(ValueError, match="invalid EA08 scenario"):
        validate_suite(changed)
