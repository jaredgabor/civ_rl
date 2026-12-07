"""SP03/SP04 relative observations, transfer, match environment and rewards."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch
from sb3_contrib import MaskablePPO

from engine.actions import EndTurn, MeleeAttack, Move
from engine.game import Game
from engine.matches import (
    MatchReason,
    MatchResult,
    MatchSpec,
    ObjectiveKind,
    TeamObjective,
)
from engine.scenarios import CityPlacement, UnitPlacement
from engine.types import Owner, UnitKind
from rl.entity_env import EntityCivSiegeEnv
from rl.entity_observation import entity_action_from_key
from rl.entity_policy import EntityAttentionActorCriticPolicy
from rl.match_env import MatchCivEnv, replay_match_actions
from rl.match_observation import build_match_decision, decision_observation
from rl.match_rewards import potential, terminal_payoff, transition_reward
from rl.match_transfer import make_match_model, transfer_actor


def small_match(
    *,
    initiative: Owner = Owner.ATTACKER,
    city_mode: bool = False,
    low_learner_hp: bool = False,
    defender_hp: int | None = None,
) -> MatchSpec:
    cities = (CityPlacement(Owner.DEFENDER, (3, 3), hp=70),) if city_mode else ()
    objectives = (
        (
            TeamObjective(ObjectiveKind.CAPTURE_CITY, 0),
            TeamObjective(ObjectiveKind.DEFEND_CITY, 0),
        )
        if city_mode
        else (
            TeamObjective(ObjectiveKind.ELIMINATE),
            TeamObjective(ObjectiveKind.ELIMINATE),
        )
    )
    return MatchSpec(
        name="small-observation",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(
                Owner.ATTACKER,
                UnitKind.WARRIOR,
                (2, 1),
                hp=5 if low_learner_hp else None,
            ),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (2, 2), hp=defender_hp),
        ),
        cities=cities,
        objectives=objectives,
        initiative=initiative,
        turn_limit=3,
    )


def test_relative_observations_objectives_absent_cities_and_reversible_keys() -> None:
    game = Game(small_match(city_mode=True))
    first = build_match_decision(
        game, episode_identity="one", perspective=Owner.ATTACKER
    )
    attacker = decision_observation(first)
    assert attacker["unit_owners"][:2].tolist() == [1, 2]
    assert attacker["objective_ref"][0] >= 0
    assert attacker["opponent_objective_ref"][0] == attacker["objective_ref"][0]
    assert attacker["global_features"][8] == 1  # own capture
    assert attacker["global_features"][21] == 1  # enemy defense
    assert all(
        entity_action_from_key(key) == action
        for key, action in zip(first.action_keys, first.actions, strict=True)
    )
    before = game.snapshot()
    with pytest.raises(ValueError, match="perspective"):
        build_match_decision(game, episode_identity="wrong", perspective=Owner.DEFENDER)
    assert game.snapshot() == before

    game.end_turn()
    second = build_match_decision(
        game, episode_identity="two", perspective=Owner.DEFENDER
    )
    defender = decision_observation(second)
    assert defender["unit_owners"][:2].tolist() == [2, 1]
    assert defender["global_features"][9] == 1  # own defense
    assert defender["global_features"][20] == 1  # enemy capture
    assert defender["unit_features"][0, 20] == 1  # attacker fortified at phase end
    assert entity_action_from_key(second.action_keys[-1]) == EndTurn(Owner.DEFENDER)

    city_free = Game(small_match(initiative=Owner.DEFENDER))
    decision = build_match_decision(
        city_free, episode_identity="city-free", perspective=Owner.DEFENDER
    )
    observation = decision_observation(decision)
    assert not observation["city_mask"].any()
    assert observation["objective_ref"].tolist() == [-1]
    assert observation["opponent_objective_ref"].tolist() == [-1]


def test_swapped_seats_and_permuted_ids_keep_relative_semantics() -> None:
    original = small_match()
    swapped = replace(
        original,
        name="swapped",
        units=tuple(
            UnitPlacement(
                Owner.DEFENDER if placement.owner == Owner.ATTACKER else Owner.ATTACKER,
                placement.kind,
                placement.position,
                placement.hp,
            )
            for placement in reversed(original.units)
        ),
        initiative=Owner.DEFENDER,
    )
    old = build_match_decision(
        Game(original), episode_identity="old", perspective=Owner.ATTACKER
    )
    new = build_match_decision(
        Game(swapped), episode_identity="new", perspective=Owner.DEFENDER
    )

    def by_position(decision):
        return {
            tuple(decision.entities.unit_coordinates[index]): (
                decision.entities.unit_owners[index],
                decision.entities.unit_features[index, 5],
            )
            for index in range(2)
        }

    assert by_position(old) == by_position(new)
    assert (
        old.entities.global_features[:20].tolist()
        == new.entities.global_features[:20].tolist()
    )
    assert all(
        entity_action_from_key(key) == action
        for key, action in zip(new.action_keys, new.actions, strict=True)
    )


def test_transfer_keeps_legacy_actor_and_initializes_new_critic() -> None:
    old = MaskablePPO(
        EntityAttentionActorCriticPolicy,
        EntityCivSiegeEnv(),
        n_steps=4,
        batch_size=4,
        device="cpu",
    )
    new = make_match_model(5)
    old_critic = old.policy.network.critic[0].weight.detach().clone()
    copied = transfer_actor(old, new)
    assert "scorer.2.weight" in copied
    assert not torch.equal(old_critic, new.policy.network.critic[0].weight)
    assert not new.policy.optimizer.state
    old_w = old.policy.network.unit_projection.weight
    new_w = new.policy.network.unit_projection.weight
    torch.testing.assert_close(new_w[:, : old_w.shape[1]], old_w)
    assert torch.count_nonzero(new_w[:, old_w.shape[1] :]) == 0
    for owner in Owner:
        env = MatchCivEnv(small_match(initiative=owner), learner_owner=owner)
        observation, _ = env.reset(seed=5)
        tensor, _ = new.policy.obs_to_tensor(observation)
        logits, value = new.policy.network(tensor)
        assert torch.isfinite(logits).all() and torch.isfinite(value).all()
        assert env.observation_space.contains(observation)


def test_match_reward_antisymmetry_and_telescoping() -> None:
    game = Game(small_match(city_mode=True))
    initial = potential(game.state, Owner.ATTACKER)
    assert initial > 0  # city damage helps the capturer, hurts the defender
    assert math.isclose(initial, -potential(game.state, Owner.DEFENDER))
    rewards = []
    for action in (EndTurn(Owner.ATTACKER), EndTurn(Owner.DEFENDER)):
        before = game.state.copy()
        game.apply(action)
        own = transition_reward(before, game.state, Owner.ATTACKER)
        enemy = transition_reward(before, game.state, Owner.DEFENDER)
        assert math.isclose(own.total, -enemy.total, abs_tol=1e-9)
        rewards.append(own.total)
    assert math.isclose(sum(rewards), potential(game.state, Owner.ATTACKER) - initial)
    assert terminal_payoff(None, game.scenario, Owner.ATTACKER) == 0
    decisive = MatchResult(Owner.ATTACKER, MatchReason.CAPTURE, 1)
    assert math.isclose(terminal_payoff(decisive, game.scenario, Owner.ATTACKER), 1.1)
    assert math.isclose(terminal_payoff(decisive, game.scenario, Owner.DEFENDER), -1.1)
    draw = MatchResult(None, MatchReason.ACTION_LIMIT, 1)
    assert terminal_payoff(draw, game.scenario, Owner.ATTACKER) == 0


class AttackOpponent:
    def choose_action(self, game: Game):
        return next(
            (a for a in game.legal_actions() if isinstance(a, MeleeAttack)),
            EndTurn(game.state.active_owner),
        )


def test_opponent_terminal_reward_and_replay_identity() -> None:
    spec = small_match(low_learner_hp=True)
    env = MatchCivEnv(spec, opponent_factory=lambda seed: AttackOpponent())
    observation, _ = env.reset(seed=9)
    before = env.game.snapshot()
    with pytest.raises(ValueError, match="index"):
        env.step(255)
    assert env.game.snapshot() == before
    index = env.candidate_snapshot.actions.index(EndTurn(Owner.ATTACKER))
    final, reward, terminated, truncated, info = env.step(index)
    assert terminated and not truncated
    assert env.game.result.winner == Owner.DEFENDER
    assert info["opponent_actions"]
    assert info["result"].reason == MatchReason.ELIMINATION
    assert not final["candidate_mask"].any()
    assert env.observation_space.contains(final)
    assert math.isclose(reward, info["episode_reward_totals"][Owner.ATTACKER])
    assert math.isclose(reward, sum(info["reward_components"].values()))
    replay = replay_match_actions(spec, env.game.seed, env.game.actions)
    assert replay.snapshot() == env.game.snapshot()


def test_opening_phase_buffer_and_action_guard() -> None:
    spec = small_match(initiative=Owner.DEFENDER, defender_hp=70)
    env = MatchCivEnv(spec, learner_owner=Owner.ATTACKER)
    _, info = env.reset(seed=4)
    assert info["opening_opponent_actions"]
    assert info["opening_reward_buffer"] != 0
    index = env.candidate_snapshot.actions.index(EndTurn(Owner.ATTACKER))
    _, reward, _, _, step_info = env.step(index)
    assert math.isclose(reward, step_info["episode_reward_totals"][Owner.ATTACKER])
    assert math.isclose(reward, sum(step_info["reward_components"].values()))
    assert (
        step_info["reward_components"]["opening_opponent_phase"]
        == info["opening_reward_buffer"]
    )

    limited = MatchCivEnv(small_match(), action_limit=1)
    limited.reset(seed=4)
    index = next(
        i
        for i, action in enumerate(limited.candidate_snapshot.actions)
        if isinstance(action, Move)
    )
    final, reward, terminated, truncated, info = limited.step(index)
    assert terminated and not truncated and math.isfinite(reward)
    assert info["result"].reason == MatchReason.ACTION_LIMIT
    assert info["result"].winner is None
    assert limited.game.legal_actions() == ()
    assert not final["candidate_mask"].any()
    replay = replay_match_actions(
        limited.scenario, limited.game.seed, limited.game.actions, action_limit=1
    )
    assert replay.snapshot() == limited.game.snapshot()
    assert replay.events == limited.game.events


def test_maskable_ppo_collects_only_learner_decisions() -> None:
    env = MatchCivEnv(small_match(), action_limit=20)
    model = MaskablePPO(
        EntityAttentionActorCriticPolicy,
        env,
        policy_kwargs={"feature_schema": "match"},
        n_steps=4,
        batch_size=4,
        n_epochs=1,
        gamma=1.0,
        device="cpu",
    )
    model.learn(total_timesteps=4)
    assert model.num_timesteps == 4
    assert model.rollout_buffer.full
    assert model.rollout_buffer.action_masks.shape[0] == 4
