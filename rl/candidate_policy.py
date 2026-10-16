"""MaskablePPO adapter for decision-local candidate scoring."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib.common.maskable.distributions import MaskableDistribution
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from rl.candidate_network import CandidateScorerNetwork
from rl.candidates import (
    DEFAULT_CANDIDATE_CAPACITY,
    DESCRIPTOR_SIZE,
)
from rl.observation import OBSERVATION_V3_SIZE


class CandidateStateExtractor(BaseFeaturesExtractor):
    """Parameter-free compatibility extractor; policy methods use raw Dict rows."""

    def __init__(self, observation_space: spaces.Dict) -> None:
        super().__init__(observation_space, features_dim=OBSERVATION_V3_SIZE)

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        return observations["state"].float()


class CandidateActorCriticPolicy(MaskableActorCriticPolicy):
    """Shared candidate scorer with a completely state-only critic."""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Callable[[float], float],
        *,
        candidate_capacity: int = DEFAULT_CANDIDATE_CAPACITY,
        state_size: int = OBSERVATION_V3_SIZE,
        descriptor_size: int = DESCRIPTOR_SIZE,
        net_arch: list[int] | dict[str, list[int]] | None = None,
        activation_fn: type[nn.Module] = nn.Tanh,
        ortho_init: bool = False,
        features_extractor_class: type[BaseFeaturesExtractor] = CandidateStateExtractor,
        features_extractor_kwargs: dict[str, Any] | None = None,
        share_features_extractor: bool = True,
        normalize_images: bool = True,
        optimizer_class: type[torch.optim.Optimizer] = torch.optim.Adam,
        optimizer_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(observation_space, spaces.Dict):
            raise ValueError("candidate policy requires a Dict observation space")
        if not isinstance(action_space, spaces.Discrete):
            raise ValueError("candidate policy requires a Discrete action space")
        if action_space.n != candidate_capacity:
            raise ValueError("candidate capacity differs from the action space")
        if state_size != OBSERVATION_V3_SIZE or descriptor_size != DESCRIPTOR_SIZE:
            raise ValueError("candidate policy dimensions differ from contract v1")
        if net_arch not in (None, []):
            raise ValueError("candidate policy uses its fixed versioned architecture")
        if activation_fn is not nn.Tanh or ortho_init or not share_features_extractor:
            raise ValueError("candidate policy architecture settings are versioned")
        if features_extractor_class is not CandidateStateExtractor:
            raise ValueError("candidate policy cannot consume a flattened Dict")
        self.candidate_capacity = candidate_capacity
        self.state_size = state_size
        self.descriptor_size = descriptor_size
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch=[],
            activation_fn=nn.Tanh,
            ortho_init=False,
            features_extractor_class=CandidateStateExtractor,
            features_extractor_kwargs=features_extractor_kwargs,
            share_features_extractor=True,
            normalize_images=normalize_images,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
        )

    def _build(self, lr_schedule: Callable[[float], float]) -> None:
        self.network = CandidateScorerNetwork(
            state_size=self.state_size, descriptor_size=self.descriptor_size
        )
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            candidate_capacity=self.candidate_capacity,
            state_size=self.state_size,
            descriptor_size=self.descriptor_size,
        )
        return data

    def _inputs(
        self, obs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not isinstance(obs, dict) or not {
            "state",
            "candidate_features",
            "candidate_keys",
            "candidate_mask",
        } <= set(obs):
            raise ValueError("candidate policy requires the complete raw Dict")
        return (
            obs["state"].float(),
            obs["candidate_features"].float(),
            obs["candidate_mask"].bool(),
        )

    def _masks(
        self,
        observation_mask: torch.Tensor,
        action_masks: np.ndarray | torch.Tensor | None,
        *,
        require_live: bool,
    ) -> torch.Tensor:
        mask = observation_mask.reshape(-1, self.candidate_capacity).bool()
        if action_masks is not None:
            supplied = torch.as_tensor(action_masks, device=mask.device).reshape(
                -1, self.candidate_capacity
            )
            supplied = supplied.bool()
            if supplied.shape != mask.shape or not torch.equal(supplied, mask):
                raise ValueError("stored action mask differs from observation mask")
        if require_live and not torch.all(mask.any(dim=1)):
            raise ValueError("cannot construct an actor distribution for an empty list")
        return mask

    def _distribution(
        self,
        obs: dict[str, torch.Tensor],
        action_masks: np.ndarray | torch.Tensor | None,
    ) -> tuple[MaskableDistribution, torch.Tensor]:
        state, features, observation_mask = self._inputs(obs)
        masks = self._masks(observation_mask, action_masks, require_live=True)
        logits, values = self.network(state, features, masks)
        distribution = self.action_dist.proba_distribution(action_logits=logits)
        distribution.apply_masking(masks)
        return distribution, values

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        deterministic: bool = False,
        action_masks: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution, values = self._distribution(obs, action_masks)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return actions.reshape((-1,)), values, log_prob

    def get_distribution(
        self,
        obs: dict[str, torch.Tensor],
        action_masks: np.ndarray | torch.Tensor | None = None,
    ) -> MaskableDistribution:
        return self._distribution(obs, action_masks)[0]

    def evaluate_actions(
        self,
        obs: dict[str, torch.Tensor],
        actions: torch.Tensor,
        action_masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        distribution, values = self._distribution(obs, action_masks)
        actions = actions.long().flatten()
        return values, distribution.log_prob(actions), distribution.entropy()

    def predict_values(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        if not isinstance(obs, dict) or "state" not in obs:
            raise ValueError("candidate value prediction requires state")
        return self.network.predict_values(obs["state"].float())
