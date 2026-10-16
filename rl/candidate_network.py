"""Portable shared state-action scorer and state-only critic."""

from __future__ import annotations

import math

import torch
from torch import nn

from rl.candidates import DESCRIPTOR_SIZE
from rl.observation import OBSERVATION_V3_SIZE

STATE_HIDDEN_SIZE = 64
ACTION_HIDDEN_SIZE = 32
SCORER_HIDDEN_SIZE = 64
EXPECTED_PARAMETER_COUNT = 40_866


class CandidateScorerNetwork(nn.Module):
    """Score every candidate with shared weights; value depends only on state."""

    def __init__(
        self,
        *,
        state_size: int = OBSERVATION_V3_SIZE,
        descriptor_size: int = DESCRIPTOR_SIZE,
        state_hidden_size: int = STATE_HIDDEN_SIZE,
        action_hidden_size: int = ACTION_HIDDEN_SIZE,
        scorer_hidden_size: int = SCORER_HIDDEN_SIZE,
    ) -> None:
        super().__init__()
        for name, value in (
            ("state_size", state_size),
            ("descriptor_size", descriptor_size),
            ("state_hidden_size", state_hidden_size),
            ("action_hidden_size", action_hidden_size),
            ("scorer_hidden_size", scorer_hidden_size),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.state_size = state_size
        self.descriptor_size = descriptor_size
        self.state_hidden_size = state_hidden_size
        self.action_hidden_size = action_hidden_size
        self.scorer_hidden_size = scorer_hidden_size
        self.state_encoder = nn.Sequential(
            nn.Linear(state_size, state_hidden_size),
            nn.Tanh(),
            nn.Linear(state_hidden_size, state_hidden_size),
            nn.Tanh(),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(descriptor_size, action_hidden_size),
            nn.Tanh(),
        )
        self.scorer = nn.Sequential(
            nn.Linear(state_hidden_size + action_hidden_size, scorer_hidden_size),
            nn.Tanh(),
            nn.Linear(scorer_hidden_size, 1),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_size, state_hidden_size),
            nn.Tanh(),
            nn.Linear(state_hidden_size, state_hidden_size),
            nn.Tanh(),
            nn.Linear(state_hidden_size, 1),
        )
        self._initialize()

    @staticmethod
    def _initialize_linear(module: nn.Module, gain: float) -> None:
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=gain)
            nn.init.zeros_(module.bias)

    def _initialize(self) -> None:
        hidden_gain = math.sqrt(2)
        for module in (
            self.state_encoder,
            self.action_encoder,
            self.scorer[0],
            self.critic[0],
            self.critic[2],
        ):
            module.apply(lambda layer: self._initialize_linear(layer, hidden_gain))
        self.scorer[2].apply(lambda layer: self._initialize_linear(layer, 0.01))
        self.critic[4].apply(lambda layer: self._initialize_linear(layer, 1.0))

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def encode_state(self, state: torch.Tensor) -> torch.Tensor:
        if state.ndim != 2 or state.shape[1] != self.state_size:
            raise ValueError(
                f"state must have shape [B, {self.state_size}], got {tuple(state.shape)}"
            )
        return self.state_encoder(state.float())

    def predict_values(self, state: torch.Tensor) -> torch.Tensor:
        if state.ndim != 2 or state.shape[1] != self.state_size:
            raise ValueError(
                f"state must have shape [B, {self.state_size}], got {tuple(state.shape)}"
            )
        return self.critic(state.float())

    def forward(
        self,
        state: torch.Tensor,
        candidate_features: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            candidate_features.ndim != 3
            or candidate_features.shape[0] != state.shape[0]
            or candidate_features.shape[2] != self.descriptor_size
        ):
            raise ValueError(
                f"candidate_features must have shape [B, K, {self.descriptor_size}]"
            )
        if candidate_mask.shape != candidate_features.shape[:2]:
            raise ValueError("candidate mask must have shape [B, K]")
        state_embedding = self.encode_state(state)
        action_embedding = self.action_encoder(candidate_features.float())
        expanded_state = state_embedding[:, None, :].expand(
            -1, candidate_features.shape[1], -1
        )
        logits = self.scorer(
            torch.cat((expanded_state, action_embedding), dim=-1)
        ).squeeze(-1)
        return logits, self.predict_values(state)
