"""Entity transformer geometry, invariance, padding, and gradients."""

import torch

from rl.entity_env import EntityCivSiegeEnv
from rl.entity_network import (
    ATTENTION_HEADS,
    EXPECTED_ENTITY_PARAMETER_COUNT,
    EntityAttentionNetwork,
    RelationBias,
)
from rl.entity_observation import MAX_TILES, UNIT_TOKEN_OFFSET


def opening() -> dict[str, torch.Tensor]:
    env = EntityCivSiegeEnv()
    observation, _ = env.reset(seed=4)
    return {name: torch.as_tensor(value)[None] for name, value in observation.items()}


def clone_observation(observation):
    return {name: value.clone() for name, value in observation.items()}


def test_entity_network_has_finite_outputs_gradients_and_fixed_count() -> None:
    torch.manual_seed(3)
    network = EntityAttentionNetwork()
    observation = opening()
    logits, values = network(observation)
    assert logits.shape == (1, 256) and values.shape == (1, 1)
    assert torch.isfinite(logits).all() and torch.isfinite(values).all()
    loss = logits[observation["candidate_mask"].bool()].sum() + values.sum()
    loss.backward()
    assert network.parameter_count == EXPECTED_ENTITY_PARAMETER_COUNT
    assert all(parameter.grad is not None for parameter in network.parameters())
    assert all(
        torch.isfinite(parameter.grad).all() for parameter in network.parameters()
    )


def test_state_token_permutation_with_remapped_references_is_invariant() -> None:
    torch.manual_seed(5)
    network = EntityAttentionNetwork().eval()
    original = opening()
    permuted = clone_observation(original)
    permutation = torch.arange(MAX_TILES - 1, -1, -1)
    for name in ("tile_features", "tile_coordinates", "tile_keys", "tile_mask"):
        permuted[name] = permuted[name][:, permutation]
    old_to_new = torch.empty(MAX_TILES, dtype=torch.long)
    old_to_new[permutation] = torch.arange(MAX_TILES)
    references = permuted["candidate_refs"].clone()
    is_tile = (references >= 1) & (references < UNIT_TOKEN_OFFSET)
    references[is_tile] = 1 + old_to_new[(references[is_tile] - 1).long()].to(
        references.dtype
    )
    permuted["candidate_refs"] = references
    with torch.no_grad():
        logits_a, values_a = network(original)
        logits_b, values_b = network(permuted)
    torch.testing.assert_close(logits_a, logits_b, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(values_a, values_b, atol=2e-5, rtol=2e-5)


def test_candidate_permutation_only_permutes_logits() -> None:
    torch.manual_seed(7)
    network = EntityAttentionNetwork().eval()
    original = opening()
    permuted = clone_observation(original)
    permutation = torch.randperm(256)
    for name in (
        "candidate_features",
        "candidate_refs",
        "candidate_keys",
        "candidate_mask",
    ):
        permuted[name] = permuted[name][:, permutation]
    with torch.no_grad():
        logits_a, values_a = network(original)
        logits_b, values_b = network(permuted)
    torch.testing.assert_close(logits_b, logits_a[:, permutation], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(values_a, values_b)


def test_masked_padding_cannot_change_valid_outputs() -> None:
    torch.manual_seed(11)
    network = EntityAttentionNetwork().eval()
    original = opening()
    perturbed = clone_observation(original)
    tile_padding = ~perturbed["tile_mask"].bool()
    unit_padding = ~perturbed["unit_mask"].bool()
    city_padding = ~perturbed["city_mask"].bool()
    candidate_padding = ~perturbed["candidate_mask"].bool()
    perturbed["tile_features"][tile_padding] = 0.75
    perturbed["unit_features"][unit_padding] = -0.5
    perturbed["city_features"][city_padding] = 0.25
    perturbed["candidate_features"][candidate_padding] = 0.9
    with torch.no_grad():
        logits_a, values_a = network(original)
        logits_b, values_b = network(perturbed)
    valid = original["candidate_mask"].bool()
    torch.testing.assert_close(logits_a[valid], logits_b[valid], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(values_a, values_b, atol=2e-5, rtol=2e-5)


def test_more_than_115_valid_candidates_and_batched_rows_work() -> None:
    network = EntityAttentionNetwork().eval()
    observation = opening()
    first = int(torch.nonzero(observation["candidate_mask"])[0, 1])
    for index in range(130):
        observation["candidate_features"][:, index] = observation["candidate_features"][
            :, first
        ]
        observation["candidate_refs"][:, index] = observation["candidate_refs"][
            :, first
        ]
        observation["candidate_mask"][:, index] = 1
    batch = {
        name: value.expand(2, *value.shape[1:]).clone()
        for name, value in observation.items()
    }
    with torch.no_grad():
        logits, values = network(batch)
    assert logits.shape == (2, 256) and values.shape == (2, 1)
    torch.testing.assert_close(logits[0], logits[1])


def test_relation_bias_uses_signed_displacement_and_river_direction() -> None:
    relation = RelationBias()
    for parameter in relation.parameters():
        parameter.data.zero_()
    relation.delta[0].weight.data[:, 0] = torch.arange(35)
    relation.river_crossing.weight.data[1, 1] = 10
    coordinates = torch.tensor([[[0, 0, 0], [1, -1, 0]]])
    categories = torch.ones((1, 2), dtype=torch.long)
    owners = torch.ones((1, 2), dtype=torch.long)
    spatial = torch.ones((1, 2), dtype=torch.bool)
    rivers = torch.zeros((1, 2, 6))
    rivers[0, 0, 0] = 1
    bias = relation(
        coordinates,
        categories,
        owners,
        spatial,
        rivers,
        coordinates,
        categories,
        owners,
        spatial,
    )
    assert bias.shape == (1, ATTENTION_HEADS, 2, 2)
    assert bias[0, 0, 0, 1] != bias[0, 0, 1, 0]
    assert bias[0, 1, 0, 1] == 10
    assert bias[0, 1, 1, 0] == 0
