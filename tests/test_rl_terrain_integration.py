"""Step 2 evaluation banks, ranking, vector metadata, and training contracts."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from replay.codec import encode_action as encode_replay_action
from replay.record import load_record
from rl.actions import END_TURN_ID
from rl.baselines import ModelPolicy
from rl.config import AgentConfig
from rl.env import CivSiegeEnv
from rl.environment_spec import (
    ACCEPTED_SUITE_DIGEST,
    ACCEPTED_TERRAIN_SUITE_DIGEST,
    EnvironmentSpec,
    PlacementSuite,
    TerrainSuite,
)
from rl.placement_evaluate import (
    EvaluationCase,
    ReferenceControllerPolicy,
    build_cases,
    build_terrain_profile_cases,
    build_terrain_profiles_cases,
    cases_digest,
    evaluate_cases,
    mountain_selection_score,
    save_placement_report,
    terrain_selection_score,
    terrain_subset_selection_score,
)
from rl.placement_suite import enumerate_candidates
from rl.placements import make_placement
from rl.terrain_controller import verify_terrain_win
from rl.terrain_layouts import PROFILES, TerrainLayout
from rl.terrain_preflight import audit_checkpoint, audit_contracts
from rl.train import _resume_parent, train

SMOKE = replace(AgentConfig(), n_envs=2, n_steps=8, batch_size=8, n_epochs=1)


def _sources(*, full_placement: bool = False) -> tuple[PlacementSuite, TerrainSuite]:
    base_train = make_placement((4, 4), ((1, 3), (2, 3)), (2, 2), split="train")
    base_validation = make_placement(
        (4, 4), ((1, 3), (2, 3)), (2, 2), split="validation"
    )
    terrain = (
        (2, 3, 2, 2, 2, 2),
        (2, 2, 3, 2, 2, 2),
        (2, 2, 2, 2, 3, 2),
        (2, 2, 2, 3, 2, 2),
        (2, 2, 2, 2, 2, 2),
        (2, 2, 2, 2, 3, 2),
    )

    def layout(base, profile, split):
        return TerrainLayout(
            f"fixture-{split}-{profile}",
            split,
            base.layout_id,
            base.city,
            base.warriors,
            base.slinger,
            base.distance_stratum,
            base.direction_sector,
            base.city_location,
            base.edge_starts,
            profile,
            terrain,
            (((0, 0), (0, 1)),),
            5,
            0,
            1,
            ("hills",),
        )

    terrain_rows = tuple(
        layout(base_train, profile, "train") for profile in PROFILES
    ) + (layout(base_validation, "hills", "validation"),)
    placements = [base_train, base_validation]
    if full_placement:
        candidates, _ = enumerate_candidates()
        for split, count in (("validation", 96), ("final", 192)):
            placements.extend(
                make_placement(row.city, row.warriors, row.slinger, split=split)
                for row in candidates[:count]
            )
    placement_suite = PlacementSuite(
        Path("placement"), ACCEPTED_SUITE_DIGEST, tuple(placements)
    )
    terrain_suite = TerrainSuite(
        Path("terrain"),
        Path("placement"),
        ACCEPTED_TERRAIN_SUITE_DIGEST,
        ACCEPTED_SUITE_DIGEST,
        terrain_rows,
    )
    return placement_suite, terrain_suite


def test_step2_case_banks_are_stable_and_have_frozen_sizes() -> None:
    placement, terrain = _sources(full_placement=True)
    validation = build_cases(placement, "open_regression_validation")
    final = build_cases(placement, "open_regression_final")
    terrain_cases = build_cases(placement, "terrain_validation", terrain)
    canonical = build_cases(placement, "canonical_terrain_validation")
    assert (len(validation), len(final), len(terrain_cases), len(canonical)) == (
        96,
        288,
        3,
        26,
    )
    assert len({case.layout_id for case in validation}) == 48
    assert len({case.layout_id for case in final}) == 96
    assert cases_digest(validation) == cases_digest(
        build_cases(placement, "open_regression_validation")
    )
    assert not {case.sampling_seed for case in validation} & {
        case.sampling_seed for case in final
    }


def test_mountain_cases_filter_existing_bank_without_changing_identities() -> None:
    placement, terrain = _sources(full_placement=True)
    mountain_row = replace(
        terrain.layouts[-1],
        layout_id="fixture-validation-mountains",
        profile="mountains",
    )
    terrain = replace(terrain, layouts=terrain.layouts + (mountain_row,))
    all_cases = build_cases(placement, "terrain_validation", terrain)
    mountain_cases = build_terrain_profile_cases(
        placement, "terrain_validation", terrain, "mountains"
    )
    expected = tuple(
        case for case in all_cases if case.layout_id == mountain_row.layout_id
    )
    assert mountain_cases == expected
    assert len(mountain_cases) == 3
    report = evaluate_cases(
        ReferenceControllerPolicy(),
        placement,
        mountain_cases,
        terrain_suite=terrain,
    )
    score = mountain_selection_score(report)
    assert score[:2] == (1.0, 1.0)
    assert score[2:] == (
        -report.summary["stochastic"]["mean_capture_turn"],
        -report.summary["stochastic"]["mean_capture_actions"],
    )
    with pytest.raises(ValueError, match="unexpected profiles"):
        mountain_selection_score(
            evaluate_cases(
                ReferenceControllerPolicy(),
                placement,
                build_cases(placement, "terrain_validation", terrain)[:3],
                terrain_suite=terrain,
            )
        )


def test_core_terrain_cases_filter_existing_bank_without_changing_identities() -> None:
    placement, terrain = _sources(full_placement=True)
    validation = terrain.layouts[-1]
    extra = tuple(
        replace(
            validation,
            layout_id=f"fixture-validation-{profile}",
            profile=profile,
        )
        for profile in ("mountains", "rivers", "mixed")
    )
    terrain = replace(terrain, layouts=terrain.layouts + extra)
    all_cases = build_cases(placement, "terrain_validation", terrain)
    core_cases = build_terrain_profiles_cases(
        placement,
        "terrain_validation",
        terrain,
        ("hills", "mountains", "rivers"),
    )
    core_layout_ids = {
        layout.layout_id
        for layout in terrain.layouts
        if layout.split == "validation" and layout.profile != "mixed"
    }
    assert core_cases == tuple(
        case for case in all_cases if case.layout_id in core_layout_ids
    )
    report = evaluate_cases(
        ReferenceControllerPolicy(),
        placement,
        core_cases,
        terrain_suite=terrain,
    )
    assert terrain_subset_selection_score(report, ("hills", "mountains", "rivers"))[
        :2
    ] == (1.0, 1.0)


def test_terrain_report_clusters_modes_and_retention_gates_dominate(tmp_path) -> None:
    placement, terrain_suite = _sources()
    terrain_cases = build_cases(placement, "terrain_validation", terrain_suite)[:3]
    terrain = evaluate_cases(
        ReferenceControllerPolicy(),
        placement,
        terrain_cases,
        terrain_suite=terrain_suite,
    )
    open_cases = (
        EvaluationCase(
            "open-det",
            "open_regression_validation",
            placement.layouts[1].layout_id,
            "validation",
            1,
            2,
            True,
        ),
        EvaluationCase(
            "open-sample",
            "open_regression_validation",
            placement.layouts[1].layout_id,
            "validation",
            1,
            3,
            False,
        ),
    )
    open_report = evaluate_cases(ReferenceControllerPolicy(), placement, open_cases)
    canonical = evaluate_cases(
        ReferenceControllerPolicy(),
        placement,
        build_cases(placement, "canonical_terrain_validation")[:2],
    )
    score = terrain_selection_score(terrain, open_report, canonical)
    assert score[:2] == (1, 1)
    assert (
        terrain.summary["by_tag_mode"]["terrain_profile"]["hills"]["deterministic"][
            "layouts"
        ]
        == 1
    )
    failed_open = replace(
        open_report,
        episodes=tuple(
            {**row, "outcome": "turn_limit"} for row in open_report.episodes
        ),
    )
    assert terrain_selection_score(terrain, failed_open, canonical)[1] == 0
    failed_canonical = replace(
        canonical,
        episodes=(
            {**canonical.episodes[0], "outcome": "turn_limit"},
            canonical.episodes[1],
        ),
    )
    assert terrain_selection_score(terrain, open_report, failed_canonical)[0] == 0
    destination = save_placement_report(terrain, tmp_path / "terrain-report")
    assert (
        json.loads((destination / "report.json").read_text())["terrain_suite_digest"]
        == ACCEPTED_TERRAIN_SUITE_DIGEST
    )
    replay_key = next(iter(terrain.replays))
    assert (
        load_record(destination / f"{replay_key}.json").verify().state.outcome.value
        == "city_captured"
    )


def test_terrain_vec_autoreset_preserves_terminal_identity() -> None:
    placement, terrain_suite = _sources()
    spec = EnvironmentSpec.terrain_train_pool()
    vec = DummyVecEnv(
        [
            lambda: CivSiegeEnv(
                environment=spec,
                suite=placement,
                terrain_suite=terrain_suite,
            )
        ]
    )
    vec.seed(29)
    vec.reset()
    for _ in range(20):
        ending = vec.envs[0]._info()
        _, _, dones, infos = vec.step([END_TURN_ID])
    assert dones[0]
    for key in (
        "scenario_family",
        "terrain_layout_id",
        "base_placement_id",
        "terrain_profile",
        "engine_seed",
    ):
        assert infos[0][key] == ending[key]
    assert infos[0]["terminal_observation"].shape == (193,)
    vec.close()


def test_preflight_contract_audit_replays_public_rl_boundary(
    monkeypatch, tmp_path
) -> None:
    placement, terrain_suite = _sources()
    monkeypatch.setattr(PlacementSuite, "load", lambda _: placement)
    monkeypatch.setattr(TerrainSuite, "load", lambda *_: terrain_suite)
    witnesses = {
        "suite_digest": terrain_suite.digest,
        "witnesses": [
            {
                "layout_id": layout.layout_id,
                "actions": [
                    encode_replay_action(action)
                    for action in verify_terrain_win(layout.scenario()).actions
                ],
            }
            for layout in terrain_suite.layouts
        ],
    }
    path = tmp_path / "witnesses.json"
    path.write_text(json.dumps(witnesses))
    result = audit_contracts("placement", "terrain", path)
    assert result["layouts_verified"] == len(terrain_suite.layouts)
    assert result["invalid_state_checks"] == len(PROFILES)
    assert result["maximum_discounted_task_error"] == pytest.approx(0, abs=1e-9)
    assert result["maximum_discounted_shaping_error"] == pytest.approx(0, abs=1e-9)


def test_terrain_training_manifest_reload_and_resume_identity(
    monkeypatch, tmp_path
) -> None:
    placement, terrain_suite = _sources()
    monkeypatch.setattr(PlacementSuite, "load", lambda _: placement)
    monkeypatch.setattr(TerrainSuite, "load", lambda *_: terrain_suite)

    def tiny_cases(selected, bank, selected_terrain=None):
        if bank == "terrain_validation":
            return build_cases(selected, bank, selected_terrain)[:2]
        if bank == "open_regression_validation":
            return (
                EvaluationCase(
                    "open-det",
                    bank,
                    selected.layouts[1].layout_id,
                    "validation",
                    1,
                    2,
                    True,
                ),
                EvaluationCase(
                    "open-sample",
                    bank,
                    selected.layouts[1].layout_id,
                    "validation",
                    1,
                    3,
                    False,
                ),
            )
        return build_cases(selected, bank)[:2]

    monkeypatch.setattr("rl.train.build_cases", tiny_cases)
    run = tmp_path / "terrain-smoke"
    result = train(
        seed=8,
        total_timesteps=160,
        directory=run,
        config=SMOKE,
        eval_every=160,
        validation_seeds=(30_000,),
        environment=EnvironmentSpec.terrain_train_pool(),
        suite_path="placement",
        terrain_suite_path="terrain",
    )
    assert result.optimizer_updates > 0 and result.invalid_actions == 0
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["version"] == 3
    assert manifest["suite_digests"] == {
        "placement": ACCEPTED_SUITE_DIGEST,
        "terrain": ACCEPTED_TERRAIN_SUITE_DIGEST,
    }
    assert set(manifest["validation_case_digests"]) == {
        "terrain_validation",
        "open_regression_validation",
        "canonical_terrain_validation",
    }
    assert (run / "validation" / "step-000000160" / "terrain" / "report.json").exists()
    assert (
        ModelPolicy.load(run / "checkpoints" / "latest.zip").environment
        == EnvironmentSpec.terrain_train_pool()
    )
    checkpoint_audit = audit_checkpoint(
        run / "checkpoints" / "initial.zip",
        run / "checkpoints" / "latest.zip",
    )
    assert checkpoint_audit["finite_parameters"]
    assert checkpoint_audit["changed_parameter_tensors"] > 0
    with (run / "episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows and all(row["scenario_family"] for row in rows)
    with pytest.raises(ValueError, match="must match"):
        _resume_parent(
            run / "checkpoints" / "latest.zip",
            seed=8,
            config=SMOKE,
            validation_seeds=(30_000,),
            environment=EnvironmentSpec.terrain_train_pool(),
            validation_case_digests={"terrain_validation": "wrong"},
        )
    manifest_path = run / "manifest.json"
    corrupted = dict(manifest)
    corrupted["suite_digests"] = {**manifest["suite_digests"], "terrain": "wrong"}
    manifest_path.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="must match"):
        _resume_parent(
            run / "checkpoints" / "latest.zip",
            seed=8,
            config=SMOKE,
            validation_seeds=(30_000,),
            environment=EnvironmentSpec.terrain_train_pool(),
            validation_case_digests=manifest["validation_case_digests"],
        )
