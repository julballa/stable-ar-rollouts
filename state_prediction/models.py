"""Next-state prediction models."""

from __future__ import annotations

import torch
import torch.nn as nn


ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class MLPDynamics(nn.Module):
    """MLP next-state predictor with optional frame stack and action conditioning."""

    def __init__(
        self,
        obs_dim: int,
        frame_stack: int = 1,
        action_dim: int = 0,
        hidden_dim: int = 256,
        num_hidden_layers: int = 2,
        predict_delta: bool = True,
        activation: str = "silu",
    ):
        super().__init__()
        act_cls = ACTIVATIONS[activation]
        self.obs_dim = int(obs_dim)
        self.frame_stack = int(frame_stack)
        self.action_dim = int(action_dim)
        input_dim = self.obs_dim * self.frame_stack + self.action_dim
        output_dim = self.obs_dim

        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), act_cls()]
        for _ in range(num_hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(act_cls())
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)
        self.predict_delta = predict_delta

    def forward(self, x: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        if self.action_dim > 0:
            if action is None:
                raise ValueError("MLPDynamics was constructed with action_dim > 0; pass an action tensor.")
            x_full = torch.cat([x, action], dim=-1)
        else:
            x_full = x
        out = self.net(x_full)
        if self.predict_delta:
            last_frame = x[..., -self.obs_dim:]
            return last_frame + out
        return out
