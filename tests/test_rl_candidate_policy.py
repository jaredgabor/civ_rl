"""Candidate scorer tensors, gradients, masked policy paths, and rollouts."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableDictRolloutBuffer

from rl.candidate_env import CandidateCivSiegeEnv
from rl.candidate_network import (
    EXPECTED_PARAMETER_COUNT,
    CandidateScorerNetwork,
)
from rl.candidate_policy import CandidateActorCriticPolicy
from rl.candidates import action_from_key


def tensor_batch(batch: int = 3, candidates: int = 7):
    generator = torch.Generator().manual_seed(4)
    state = torch.rand((batch, 193), generator=generator)
    features = torch.rand((batch, candidates, 42), generator=generator)
    mask = torch.ones((batch, candidates), dtype=torch.bool)
    return state, features, mask


def test_network_parameter_count_shapes_padding_and_permutation() -> None:
    network = CandidateScorerNetwork()
    assert network.parameter_count == EXPECTED_PARAMETER_COUNT
    state, features, mask = tensor_batch(batch=2, candidates=120)
    mask[:, 5:] = False
    changed_padding = features.clone()
    changed_padding[:, 5:] = torch.randn_like(changed_padding[:, 5:])
    logits, values = network(state, features, mask)
    changed_logits, changed_values = network(state, changed_padding, mask)
    assert logits.shape == changed_logits.shape == (2, 120)
    assert values.shape == changed_values.shape == (2, 1)
    torch.testing.assert_close(logits[:, :5], changed_logits[:, :5])
    torch.testing.assert_close(values, changed_values)

    permutation = torch.tensor([2, 0, 4, 1, 3, *range(5, 120)])
    permuted, permuted_values = network(
        state, features[:, permutation], mask[:, permutation]
    )
    torch.testing.assert_close(permuted, logits[:, permutation])
    torch.testing.assert_close(permuted_values, values)


def test_batched_and_per_state_outputs_and_gradients_agree() -> None:
    batched = CandidateScorerNetwork()
    separate = deepcopy(batched)
    state, features, mask = tensor_batch(batch=3, candidates=6)
    batch_logits, batch_values = batched(state, features, mask)
    batch_loss = batch_logits.sum() + batch_values.sum()
    batch_loss.backward()

    rows = [
        separate(state[i : i + 1], features[i : i + 1], mask[i : i + 1])
        for i in range(3)
    ]
    separate_loss = sum(logits.sum() + values.sum() for logits, values in rows)
    separate_loss.backward()
    torch.testing.assert_close(batch_logits, torch.cat([row[0] for row in rows]))
    torch.testing.assert_close(batch_values, torch.cat([row[1] for row in rows]))
    for first, second in zip(batched.parameters(), separate.parameters()):
        assert first.grad is not None and second.grad is not None
        torch.testing.assert_close(first.grad, second.grad, rtol=1e-4, atol=5e-6)
    for module in (batched.state_encoder, batched.action_encoder, batched.scorer):
        assert all(parameter.grad is not None for parameter in module.parameters())


def make_model(n_steps: int = 8) -> tuple[CandidateCivSiegeEnv, MaskablePPO]:
    env = CandidateCivSiegeEnv()
    model = MaskablePPO(
        CandidateActorCriticPolicy,
        env,
        n_steps=n_steps,
        batch_size=4,
        n_epochs=1,
        seed=3,
        device="cpu",
    )
    return env, model


def test_policy_paths_share_distribution_and_ignore_keys() -> None:
    env, model = make_model()
    observation, _ = env.reset(seed=8)
    obs, _ = model.policy.obs_to_tensor(observation)
    masks = env.action_masks()[None, :]
    actions, values, log_prob = model.policy(
        obs, deterministic=True, action_masks=masks
    )
    distribution = model.policy.get_distribution(obs, action_masks=masks)
    assert actions.item() == distribution.mode().item()
    torch.testing.assert_close(log_prob, distribution.log_prob(actions))
    evaluated_values, evaluated_log_prob, entropy = model.policy.evaluate_actions(
        obs, actions, action_masks=torch.as_tensor(masks)
    )
    torch.testing.assert_close(values, evaluated_values)
    torch.testing.assert_close(log_prob, evaluated_log_prob)
    assert entropy is not None and torch.isfinite(entropy).all()

    altered = {name: value.clone() for name, value in obs.items()}
    altered["candidate_keys"][:] = 19
    altered_distribution = model.policy.get_distribution(altered, action_masks=masks)
    torch.testing.assert_close(
        distribution.distribution.probs, altered_distribution.distribution.probs
    )
    optimizer_ids = {
        id(parameter)
        for group in model.policy.optimizer.param_groups
        for parameter in group["params"]
    }
    assert optimizer_ids == {id(parameter) for parameter in model.policy.parameters()}
    assert sum(parameter.numel() for parameter in model.policy.parameters()) == (
        EXPECTED_PARAMETER_COUNT
    )


def test_mask_mismatch_and_terminal_actor_rejected_but_value_supported() -> None:
    env, model = make_model()
    observation, _ = env.reset(seed=1)
    obs, _ = model.policy.obs_to_tensor(observation)
    wrong = env.action_masks()[None, :]
    wrong[0, 0] = not wrong[0, 0]
    with pytest.raises(ValueError, match="differs"):
        model.policy.get_distribution(obs, action_masks=wrong)

    terminal = {name: value.clone() for name, value in obs.items()}
    terminal["candidate_mask"][:] = 0
    terminal["candidate_features"][:] = 0
    terminal["candidate_keys"][:] = -1
    values = model.policy.predict_values(terminal)
    assert values.shape == (1, 1) and torch.isfinite(values).all()
    with pytest.raises(ValueError, match="empty"):
        model.policy.get_distribution(terminal)


def test_masked_probabilities_are_per_state_and_invalid_rows_are_zero() -> None:
    env, model = make_model()
    first, _ = env.reset(seed=0)
    second = {name: value.copy() for name, value in first.items()}
    second["state"] = 1 - second["state"]
    batch = {name: np.stack((first[name], second[name])) for name in first}
    tensors, _ = model.policy.obs_to_tensor(batch)
    distribution = model.policy.get_distribution(tensors)
    probabilities = distribution.distribution.probs
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(2))
    mask = torch.as_tensor(batch["candidate_mask"]).bool()
    assert not probabilities[~mask].any()


def test_real_rollout_preserves_raw_candidates_masks_and_updates_finitely() -> None:
    _, model = make_model(n_steps=16)
    before = [parameter.detach().clone() for parameter in model.policy.parameters()]
    model.learn(total_timesteps=16)
    buffer = model.rollout_buffer
    assert isinstance(buffer, MaskableDictRolloutBuffer)
    observations = buffer.observations
    np.testing.assert_array_equal(
        observations["candidate_mask"].astype(bool),
        buffer.action_masks.astype(bool),
    )
    actions = buffer.actions.astype(int).reshape(-1)
    for row, selected in enumerate(actions):
        assert observations["candidate_mask"][row, selected]
        key = tuple(
            int(value) for value in observations["candidate_keys"][row, selected]
        )
        assert action_from_key(key) is not None
    assert any(
        not torch.equal(old, new) for old, new in zip(before, model.policy.parameters())
    )
    assert all(
        torch.isfinite(parameter).all() for parameter in model.policy.parameters()
    )
