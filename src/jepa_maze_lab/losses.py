"""PLDM objective (Sobal et al. 2025, eq. 3): prediction plus VICReg-style regularisers.

    L = L_sim + alpha * L_var + beta * L_cov + delta * L_time-sim + omega * L_IDM

All terms act on flat embeddings shaped (B, T, D). ``L_var`` and ``L_cov`` are computed
over the batch at every time step, then averaged over time; with
``LossWeights.regularise_first_only``, on the first time step only, as PLDM's code does.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class LossWeights:
    """Coefficients of each term; defaults are PLDM's Two-Rooms values (appendix D)."""

    alpha: float = 4.0
    """Variance hinge (``L_var``)."""
    beta: float = 6.9
    """Covariance decorrelation (``L_cov``)."""
    delta: float = 0.75
    """Temporal smoothness of the encodings (``L_time-sim``)."""
    omega: float = 0.0
    """Inverse dynamics (``L_IDM``)."""
    std_margin: float = 1.0
    """Target standard deviation of every embedding dimension in ``L_var``."""
    regularise_first_only: bool = False
    """Apply ``L_var`` and ``L_cov`` to the first encoding of each sequence only (PLDM's
    code) instead of every encoding (the default here, set in 3.3)."""

    def to_dict(self) -> dict:
        return asdict(self)


def sim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error between predicted and encoded embeddings."""
    return (pred - target).pow(2).mean()


def var_loss(z: torch.Tensor, margin: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    """Hinge on the batch standard deviation of every dimension; ``z`` (B, T, D)."""
    std = torch.sqrt(z.var(dim=0) + eps)
    return F.relu(margin - std).mean()


def cov_loss(z: torch.Tensor) -> torch.Tensor:
    """Squared off-diagonal batch covariances, divided by their count ``D (D - 1)``,
    at every time step, averaged over time; ``z`` (B, T, D)."""
    b, _, d = z.shape
    x = (z - z.mean(dim=0)).transpose(0, 1)  # (T, B, D)
    cov = x.transpose(1, 2) @ x / (b - 1)  # (T, D, D)
    off = cov.pow(2).sum(dim=(1, 2)) - torch.diagonal(cov, dim1=1, dim2=2).pow(2).sum(dim=1)
    return (off / (d * (d - 1))).mean()


def time_sim_loss(z: torch.Tensor) -> torch.Tensor:
    """Mean squared distance between consecutive encodings; ``z`` (B, T, D)."""
    return (z[:, 1:] - z[:, :-1]).pow(2).mean()


def idm_loss(pred_actions: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    return (pred_actions - actions).pow(2).mean()


def pldm_loss(
    model, z: torch.Tensor, pred: torch.Tensor, actions: torch.Tensor, w: LossWeights
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Total loss and its terms (detached), for encodings ``z`` (B, H+1, D), predictions
    ``pred`` (B, H, D) of ``z[:, 1:]`` and the actions (B, H, A) between them.

    A term whose weight is zero is not computed (it would add nothing to the gradient).
    """
    terms = {"sim": sim_loss(pred, z[:, 1:])}
    reg = z[:, :1] if w.regularise_first_only else z
    if w.alpha:
        terms["var"] = var_loss(reg, w.std_margin)
    if w.beta:
        terms["cov"] = cov_loss(reg)
    if w.delta:
        terms["time_sim"] = time_sim_loss(z)
    if w.omega:
        terms["idm"] = idm_loss(model.inverse_dynamics(z[:, :-1], z[:, 1:]), actions)
    coef = {"sim": 1.0, "var": w.alpha, "cov": w.beta, "time_sim": w.delta, "idm": w.omega}
    total = sum(coef[k] * v for k, v in terms.items())
    return total, {"loss": total.detach(), **{k: v.detach() for k, v in terms.items()}}
