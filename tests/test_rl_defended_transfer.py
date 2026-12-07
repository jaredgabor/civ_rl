"""D06 EA08 optimizer handoff and unchanged city-capture reward contract."""

import json
import shutil
from dataclasses import replace

import pytest
from sb3_contrib import MaskablePPO

from engine.actions import EndTurn
from engine.defended_scenarios import make_defended_city_scenario
from engine.scenarios import CityPlacement, ScenarioSpec, UnitPlacement
from engine.scripted_defender import DefenderPolicy
from engine.types import Owner, UnitKind
from rl.baselines import ModelPolicy
from rl.config import AgentConfig, contracts_compatible_for_entity_upgrade
from rl.defended_transfer import EA08_ENTITY_CONTRACT, load_defended_continuation
from rl.entity_env import EntityCivSiegeEnv, entity_contract_versions
from rl.environment_spec import EnvironmentSpec
from rl.model import ENTITY_ATTENTION_SCORER, make_model, model_metadata
from rl.rewards import reward_parameters
from rl.train import _resume_parent, training_state_identity


@pytest.fixture
def selected_ea08_checkpoint(tmp_path):
    config = replace(AgentConfig(), n_envs=1, n_steps=4, batch_size=4, n_epochs=1)
    env = EntityCivSiegeEnv(config=config)
    model = make_model(ENTITY_ATTENTION_SCORER, env, config=config, seed=11)
    model.learn(total_timesteps=4)
    run = tmp_path / "ea08-pilot"
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True)
    selected = checkpoints / "selected.zip"
    model.save(selected)
    manifest = {
        "status": "complete",
        "stage": "ea08-variable-pilot",
        "seed": 11,
        "segment_seed": 11,
        "initial_environment_seeds": [11],
        "environment_spec": EnvironmentSpec.ea08_train_pool().to_dict(),
        "contract_versions": EA08_ENTITY_CONTRACT,
        "config": config.to_dict(),
        "reward_parameters": reward_parameters(config),
        "model": model_metadata(ENTITY_ATTENTION_SCORER, model=model),
        "result": {"cumulative_timesteps": 4},
    }
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "selection.json").write_text(json.dumps({"step": 4}))
    env.close()
    return selected


def test_entity_schema_upgrade_is_narrow_and_reward_unchanged() -> None:
    current = entity_contract_versions()
    assert contracts_compatible_for_entity_upgrade(EA08_ENTITY_CONTRACT, current)
    assert current["reward"] == EA08_ENTITY_CONTRACT["reward"] == 3
    assert {key for key in current if current[key] != EA08_ENTITY_CONTRACT[key]} == {
        "observation",
        "entity_schema",
        "action",
        "candidate_snapshot",
    }
    wrong_key = dict(EA08_ENTITY_CONTRACT, action_key=1)
    assert not contracts_compatible_for_entity_upgrade(wrong_key, current)
    wrong_reward = dict(EA08_ENTITY_CONTRACT, reward=99)
    assert not contracts_compatible_for_entity_upgrade(wrong_reward, current)


def test_selected_ea08_checkpoint_loads_exact_policy_optimizer_and_steps(
    selected_ea08_checkpoint,
) -> None:
    scenario = make_defended_city_scenario(73)
    source = MaskablePPO.load(selected_ea08_checkpoint, device="cpu")
    source_state = training_state_identity(source)
    model, vec, receipt = load_defended_continuation(
        selected_ea08_checkpoint, scenario, target_seed=31
    )
    try:
        assert model.observation_space == source.observation_space
        assert model.action_space == source.action_space
        assert training_state_identity(model) == source_state
        assert receipt["source_training_state"] == receipt["loaded_training_state"]
        assert receipt["optimizer_loaded_intact"]
        assert receipt["source_selected_step"] == model.num_timesteps == 4
        assert receipt["source_seed"] == 11
        assert receipt["target_initial_environment_seeds"] == [31]
        assert receipt["reward_contract_unchanged"]
        assert receipt["source_contract_versions"] == EA08_ENTITY_CONTRACT
        assert receipt["target_contract_versions"] == entity_contract_versions()
        assert receipt["target_scenario"] == scenario.name
        assert len(receipt["source_checkpoint_sha256"]) == 64
        assert vec.envs[0].game.state.units.live_ids(Owner.DEFENDER)
        assert vec.envs[0]._defender is not None
    finally:
        vec.close()


def test_loaded_optimizer_can_continue_on_defended_episode(
    selected_ea08_checkpoint,
) -> None:
    model, vec, receipt = load_defended_continuation(
        selected_ea08_checkpoint,
        make_defended_city_scenario(17),
        target_seed=31,
    )
    try:
        model.learn(total_timesteps=4, reset_num_timesteps=False)
        assert model.num_timesteps == receipt["source_selected_step"] + 4
        assert model._n_updates > receipt["source_training_state"]["optimizer_updates"]
        assert (
            training_state_identity(model)["optimizer_sha256"]
            != receipt["source_training_state"]["optimizer_sha256"]
        )
    finally:
        vec.close()


def test_old_ea08_checkpoint_remains_loadable_on_nondefended_maps(
    selected_ea08_checkpoint,
) -> None:
    policy = ModelPolicy.load(selected_ea08_checkpoint)
    assert policy.model_family == ENTITY_ATTENTION_SCORER
    env = EntityCivSiegeEnv(config=policy.config)
    observation, info = env.reset(seed=29)
    assert info["defender_policy"] is None
    action, _ = policy.model.predict(
        observation, action_masks=env.action_masks(), deterministic=True
    )
    assert env.action_masks()[int(action)]
    before = env.game.snapshot()
    index = env.candidate_snapshot.actions.index(EndTurn(Owner.ATTACKER))
    _, reward, _, _, step_info = env.step(index)
    assert step_info["attacker_decision_count"] == step_info["action_count"] == 1
    assert step_info["defender_phase_actions"] == ()
    assert reward == 0.0
    assert env.game.snapshot() != before
    env.close()


def test_old_ea08_checkpoint_can_resume_open_training_contract(
    selected_ea08_checkpoint,
) -> None:
    run = selected_ea08_checkpoint.parent.parent
    latest = selected_ea08_checkpoint.parent / "latest.zip"
    shutil.copy2(selected_ea08_checkpoint, latest)
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    validation = {"layout_generalization": "layout", "size_interpolation": "size"}
    manifest.update(
        fixed_opening_protocol=None,
        fixed_opening_stop_on_success=False,
        validation_seeds=[101],
        validation_case_digests=validation,
        suite_digests={"ea08": EnvironmentSpec.ea08_train_pool().suite_digest},
    )
    manifest_path.write_text(json.dumps(manifest))
    (run / "selection.json").write_text(json.dumps({"step": 4, "score": [0.0] * 7}))
    parent, score = _resume_parent(
        latest,
        seed=11,
        config=AgentConfig.from_dict(manifest["config"]),
        validation_seeds=(101,),
        environment=EnvironmentSpec.ea08_train_pool(),
        validation_case_digests=validation,
        model_family=ENTITY_ATTENTION_SCORER,
    )
    assert parent["contract_versions"] == EA08_ENTITY_CONTRACT
    assert score == (0.0,) * 7


@pytest.mark.parametrize(
    "manifest_change,selection_change",
    [
        ({"contract_versions": {"observation": 999}}, None),
        ({"stage": "ea08-variable-smoke"}, None),
        ({"reward_parameters": {}}, None),
        (None, {"step": 999}),
    ],
)
def test_handoff_rejects_bad_provenance(
    selected_ea08_checkpoint, manifest_change, selection_change
) -> None:
    run = selected_ea08_checkpoint.parent.parent
    if manifest_change:
        path = run / "manifest.json"
        data = json.loads(path.read_text())
        data.update(manifest_change)
        path.write_text(json.dumps(data))
    if selection_change:
        (run / "selection.json").write_text(json.dumps(selection_change))
    with pytest.raises(ValueError):
        load_defended_continuation(
            selected_ea08_checkpoint,
            make_defended_city_scenario(3),
            target_seed=9,
        )


def test_unit_damage_does_not_create_farmable_reward() -> None:
    scenario = ScenarioSpec(
        name="d06-unit-damage-only",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (3, 0)),
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (5, 0)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (3, 1)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (3, 3)),),
    )
    env = EntityCivSiegeEnv(
        scenario=scenario, defender_policy=DefenderPolicy.AGGRESSIVE
    )
    env.reset(seed=4)
    index = env.candidate_snapshot.actions.index(EndTurn(Owner.ATTACKER))
    _, reward, _, _, info = env.step(index)
    assert info["defender_phase_damage_to_attackers"] > 0
    assert info["city_hp"] == env.game.scenario.rules.city_max_hp
    assert info["task_reward"] == info["shaping_reward"] == reward == 0.0
    env.close()
