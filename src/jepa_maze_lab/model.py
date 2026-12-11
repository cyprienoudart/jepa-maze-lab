"""PLDM world model: a convolutional encoder and an action-conditioned recurrent predictor.

Following PLDM (Sobal et al. 2025, section 3.3 and appendix D): an Impala-style encoder
ends with a LayerNorm and maps an observation ``s_t`` to a flat embedding ``z_t``; a GRU,
whose hidden state starts from ``z_0``, reads one action per step and outputs the
predicted next embedding, again through a LayerNorm. The predictor is unrolled over the
whole horizon from ``z_0`` alone (no teacher forcing).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from jepa_maze_lab.env import MAX_STEP


@dataclass(frozen=True)
class ModelConfig:
    """Architecture; equal configs build identical modules (given the torch seed)."""

    in_channels: int = 2
    image_size: int = 64
    channels: tuple[int, ...] = (16, 32, 32)
    """Width of each Impala stage; every stage halves the resolution."""
    blocks: int = 1
    """Residual blocks per stage."""
    embed_dim: int = 256
    gru_layers: int = 2
    action_dim: int = 2
    idm_hidden: int = 256
    """Hidden width of the inverse dynamics head (used only when its loss weight is > 0)."""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ModelConfig:
        return cls(**{**d, "channels": tuple(d["channels"])})


class _ResBlock(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class Encoder(nn.Module):
    """Impala-style CNN: per stage a stride-2 conv and residual blocks; then a linear map
    to ``embed_dim`` and a LayerNorm. Input uint8 or float in [0, 255].

    Impala downsamples with a full-resolution conv and a max pool; a stride-2 conv does
    the same job about four times faster on MPS, which keeps a run to a few minutes."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c_in = cfg.in_channels
        for c in cfg.channels:
            layers.append(nn.Conv2d(c_in, c, 3, stride=2, padding=1))
            layers += [_ResBlock(c) for _ in range(cfg.blocks)]
            c_in = c
        self.conv = nn.Sequential(*layers)
        side = cfg.image_size
        for _ in cfg.channels:
            side = (side + 1) // 2
        self.fc = nn.Linear(c_in * side * side, cfg.embed_dim)
        self.ln = nn.LayerNorm(cfg.embed_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.float() / 255.0
        x = F.relu(self.conv(x))
        return self.ln(self.fc(x.flatten(1)))


class Predictor(nn.Module):
    """GRU of ``gru_layers`` layers; every layer's hidden state starts at ``z_0``. Each
    step reads one action (scaled by ``MAX_STEP``) and outputs the next embedding."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.layers = cfg.gru_layers
        self.gru = nn.GRU(cfg.action_dim, cfg.embed_dim, num_layers=cfg.gru_layers, batch_first=True)
        self.ln = nn.LayerNorm(cfg.embed_dim)

    def forward(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """``z0`` (B, D), ``actions`` (B, H, A) -> predictions (B, H, D) of ``z_1..z_H``."""
        h0 = z0.unsqueeze(0).expand(self.layers, -1, -1).contiguous()
        out, _ = self.gru(actions / MAX_STEP, h0)
        return self.ln(out)


class WorldModel(nn.Module):
    """Encoder, predictor and an inverse dynamics head (``a_t`` from ``z_t, z_{t+1}``)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg
        self.encoder = Encoder(cfg)
        self.predictor = Predictor(cfg)
        self.idm = nn.Sequential(
            nn.Linear(2 * cfg.embed_dim, cfg.idm_hidden), nn.ReLU(), nn.Linear(cfg.idm_hidden, cfg.action_dim)
        )

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Observations (..., C, H, W) -> embeddings (..., D)."""
        lead = obs.shape[:-3]
        z = self.encoder(obs.reshape(-1, *obs.shape[-3:]))
        return z.reshape(*lead, -1)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Open-loop prediction: ``z0`` (B, D), ``actions`` (B, H, A) -> (B, H, D)."""
        return self.predictor(z0, actions)

    def inverse_dynamics(self, z: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        """Actions (..., A), in the units of the environment, explaining ``z -> z_next``."""
        return self.idm(torch.cat([z, z_next], dim=-1)) * MAX_STEP

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``obs`` (B, H+1, C, H, W), ``actions`` (B, H, A) -> encodings (B, H+1, D) and
        predictions (B, H, D) of encodings 1..H, unrolled from encoding 0."""
        z = self.encode(obs)
        return z, self.rollout(z[:, 0], actions)
