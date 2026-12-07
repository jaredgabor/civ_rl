"""Attacker-only defended transitions and replayable PPO candidate rows."""

from dataclasses import replace

import numpy as np
import pytest

from engine.actions import EndTurn, MeleeAttack, RangedAttack
from engine.defended_scenarios import make_defended_city_scenario
from engine.rules import STANDARD_RULES
from engine.scenarios import CityPlacement, ScenarioSpec, UnitPlacement
from engine.scripted_defender import DefenderPolicy
from engine.types import Outcome, Owner, TargetKind, UnitKind
from replay.codec import encode_action
from replay.record import record_game
from rl.config import AgentConfig
from rl.entity_env import EntityCivSiegeEnv, entity_contract_versions
from rl.entity_observation import (
    CITY_TOKEN_OFFSET,
    TOKEN_CAPACITY,
    audit_entity_candidate_steps,
    build_entity_candidate_snapshot,
    entity_action_from_key,
    entity_action_key,
)
from rl.model import ENTITY_ATTENTION_SCORER, make_model
from rl.rewards import transition_reward


def defended_scenario(*, turn_limit: int = 2) -> ScenarioSpec:
    return ScenarioSpec(
        name="defended-entity-test",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (3, 0)),
            UnitPlacement(Owner.ATTACKER, UnitKind.ARCHER, (2, 1)),
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (5, 0)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (3, 1)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (3, 3)),),
        turn_limit=turn_limit,
    )


def test_attacker_end_turn_includes_whole_defender_phase_and_reward() -> None:
    env = EntityCivSiegeEnv(
        scenario=defended_scenario(), defender_policy=DefenderPolicy.AGGRESSIVE
    )
    opening, info = env.reset(seed=9)
    assert env.observation_space.contains(opening)
    assert info["defender_policy"] == "aggressive"
    assert env.game.state.active_owner == Owner.ATTACKER
    assert any(
        isinstance(action, (MeleeAttack, RangedAttack))
        and action.target_kind == TargetKind.UNIT
        for action in env.candidate_snapshot.actions
    )
    assert opening["unit_features"][3, 5] == 1.0
    before = env.game.snapshot()
    index = env.candidate_snapshot.actions.index(EndTurn(Owner.ATTACKER))
    observation, reward, terminated, truncated, info = env.step(index)
    assert not terminated and not truncated
    assert env.game.state.active_owner == Owner.ATTACKER
    assert env.game.state.turn == 2
    assert len(info["defender_phase_actions"]) == 2
    assert isinstance(info["defender_phase_actions"][0], MeleeAttack)
    assert info["defender_phase_actions"][-1] == EndTurn(Owner.DEFENDER)
    assert info["defender_phase_damage_to_attackers"] > 0
    assert info["attacker_decision_count"] == 1
    assert info["action_count"] == 3
    assert info["events"][-1] == env.game.events[-1]
    assert env.observation_space.contains(observation)
    assert reward == pytest.approx(
        transition_reward(before, env.game.snapshot(), env.config, action_count=1).total
    )
    assert all(
        action != EndTurn(Owner.DEFENDER) for action in env.candidate_snapshot.actions
    )


def test_defender_phase_can_terminate_inside_one_attacker_step() -> None:
    env = EntityCivSiegeEnv(
        scenario=defended_scenario(turn_limit=1),
        defender_policy=DefenderPolicy.PASSIVE,
    )
    env.reset(seed=5)
    before = env.game.snapshot()
    index = env.candidate_snapshot.actions.index(EndTurn(Owner.ATTACKER))
    observation, reward, terminated, _, info = env.step(index)
    assert terminated
    assert env.game.state.outcome == Outcome.TURN_LIMIT
    assert observation["candidate_mask"].sum() == 0
    assert info["attacker_decision_count"] == 1
    assert info["episode_action_trace"] == env.game.actions
    assert info["defender_phase_actions"][-1] == EndTurn(Owner.DEFENDER)
    assert reward == pytest.approx(
        transition_reward(before, env.game.snapshot(), env.config, action_count=1).total
    )
    assert reward != pytest.approx(
        transition_reward(before, env.game.snapshot(), env.config, action_count=3).total
    )


def test_saved_sidecar_reconstructs_hidden_defender_actions() -> None:
    env = EntityCivSiegeEnv(
        scenario=defended_scenario(), defender_policy=DefenderPolicy.AGGRESSIVE
    )
    env.reset(seed=9)
    decision = env.candidate_snapshot
    index = decision.actions.index(EndTurn(Owner.ATTACKER))
    _, _, _, _, info = env.step(index)
    record = record_game(env.game)
    row = {
        "candidate_index": index,
        "typed_action_key": list(decision.action_keys[index]),
        "candidate_list_digest": decision.decision_digest,
        "candidate_count": decision.candidate_count,
        "candidate_episode_identity": decision.episode_identity,
        "defender_phase_actions": [
            encode_action(action) for action in info["defender_phase_actions"]
        ],
    }
    audit_entity_candidate_steps(record, [row])
    row["defender_phase_actions"] = []
    with pytest.raises(ValueError, match="step count differs"):
        audit_entity_candidate_steps(record, [row])


def test_invalid_action_preserves_defended_state_and_trace() -> None:
    env = EntityCivSiegeEnv(scenario=defended_scenario())
    observation, _ = env.reset(seed=4)
    before = env.game.snapshot()
    result = env.step(env.candidate_snapshot.candidate_count)
    assert result[4]["invalid_action"]
    assert result[4]["defender_phase_actions"] == ()
    assert env.game.snapshot() == before
    assert env.game.actions == ()
    for name in observation:
        np.testing.assert_array_equal(result[0][name], observation[name])


def test_failed_post_phase_candidate_build_rolls_back_engine_and_script(
    monkeypatch,
) -> None:
    env = EntityCivSiegeEnv(
        scenario=defended_scenario(), defender_policy=DefenderPolicy.AGGRESSIVE
    )
    env.reset(seed=4)
    before = env.game.snapshot()
    decision = env.candidate_snapshot
    index = decision.actions.index(EndTurn(Owner.ATTACKER))

    def reject_candidates():
        raise RuntimeError("candidate rebuild failed")

    monkeypatch.setattr(env, "_build_candidates", reject_candidates)
    with pytest.raises(RuntimeError, match="candidate rebuild failed"):
        env.step(index)
    assert env.game.snapshot() == before
    assert env.game.actions == ()
    assert env.candidate_snapshot is decision
    assert env._defender.actions == ()
    assert env._last_defender_actions == ()


def test_unit_attack_candidate_features_references_and_mask() -> None:
    env = EntityCivSiegeEnv(scenario=defended_scenario())
    observation, _ = env.reset(seed=3)
    attack = MeleeAttack(0, TargetKind.UNIT, 3)
    index = env.candidate_snapshot.actions.index(attack)
    assert observation["candidate_mask"][index] == 1
    assert env.action_masks()[index]
    assert tuple(observation["candidate_keys"][index]) == entity_action_key(attack)
    assert tuple(observation["candidate_refs"][index]) == (
        env.candidate_snapshot.entities.unit_token_by_id[0],
        env.candidate_snapshot.entities.unit_token_by_id[3],
    )
    descriptor = observation["candidate_features"][index]
    assert descriptor[18] == descriptor[20] == 1.0
    assert descriptor[21] == 0.0
    assert descriptor[24] == 1.0


def test_garrison_and_effective_city_defense_are_observable() -> None:
    scenario = ScenarioSpec(
        name="entity-garrison",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (3, 2)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (3, 3)),
        ),
        cities=(CityPlacement(Owner.DEFENDER, (3, 3)),),
        rules=replace(STANDARD_RULES, city_strength=10),
    )
    env = EntityCivSiegeEnv(scenario=scenario)
    observation, info = env.reset(seed=1)
    assert observation["city_features"][0, 5] == 0.1
    assert observation["city_features"][0, 12] == 1.0
    assert observation["city_features"][0, 13] == 0.2
    assert observation["objective_ref"][0] == CITY_TOKEN_OFFSET
    assert info["contract_versions"] == entity_contract_versions()
    city_attack = MeleeAttack(0, TargetKind.CITY, 0)
    assert city_attack in env.candidate_snapshot.actions
    assert MeleeAttack(0, TargetKind.UNIT, 1) not in env.candidate_snapshot.actions
    city_index = env.candidate_snapshot.actions.index(city_attack)
    assert observation["candidate_refs"][city_index, 1] == CITY_TOKEN_OFFSET
    assert observation["candidate_features"][city_index, 21] == 1.0


def test_maximum_planned_defended_capacity_and_unit_target_identity() -> None:
    scenario = make_defended_city_scenario(41, attacker_count=6, width=12, height=12)
    env = EntityCivSiegeEnv(scenario=scenario)
    observation, _ = env.reset(seed=41)
    assert observation["tile_mask"].sum() == 144
    assert observation["unit_mask"].sum() == 7
    assert 1 + 144 + 7 + 1 <= TOKEN_CAPACITY
    # At most six neighboring moves, one defender target and one city target
    # per attacker, plus the global EndTurn action.
    assert env.candidate_snapshot.candidate_count <= 6 * (6 + 2) + 1 < 256
    assert env.observation_space.contains(observation)
    for key, action in zip(
        env.candidate_snapshot.action_keys, env.candidate_snapshot.actions, strict=True
    ):
        assert entity_action_from_key(key) == action
        assert entity_action_key(action) == key


def test_saved_ppo_rollout_rows_reconstruct_exact_defended_candidates() -> None:
    config = replace(AgentConfig(), n_envs=1, n_steps=4, batch_size=4, n_epochs=1)
    env = EntityCivSiegeEnv(scenario=defended_scenario(), config=config)
    recorded = []
    original_step = env.step

    def record_step(action):
        recorded.append(
            build_entity_candidate_snapshot(
                env.game,
                episode_identity=env._episode_identity(),
            )
        )
        return original_step(action)

    env.step = record_step
    model = make_model(ENTITY_ATTENTION_SCORER, env, config=config, seed=7)
    model.learn(total_timesteps=4)
    buffer = model.rollout_buffer
    assert len(recorded) == 4
    for row, decision in enumerate(recorded):
        count = decision.candidate_count
        saved_keys = buffer.observations["candidate_keys"][row]
        saved_features = buffer.observations["candidate_features"][row]
        saved_refs = buffer.observations["candidate_refs"][row]
        saved_mask = buffer.action_masks[row]
        assert int(saved_mask.sum()) == count
        np.testing.assert_array_equal(saved_keys[:count], decision.key_array)
        np.testing.assert_array_equal(saved_features[:count], decision.descriptors)
        np.testing.assert_array_equal(saved_refs[:count], decision.references)
        selected = int(buffer.actions[row, 0])
        assert bool(saved_mask[selected])
        assert (
            entity_action_from_key(tuple(map(int, saved_keys[selected])))
            == (decision.actions[selected])
        )
