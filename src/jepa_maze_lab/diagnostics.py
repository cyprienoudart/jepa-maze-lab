"""Diagnostics of a trained world model that do not need the planner.

:func:`action_sensitivity` asks whether the predictor uses the action. From the same
start state, a model that reads its actions predicts different embeddings for different
action sequences; one that ignores them predicts the same embedding whatever the
actions, and a planner then has no slope towards the goal (the failure seen on random
data in 3.6).

For ``n_states`` start states and ``n_actions`` random action sequences per state
(each step: uniform heading, length uniform on ``[0, MAX_STEP]``, the random policy of
:mod:`jepa_maze_lab.data`), at every horizon ``h``:

- ``pred_action_spread``: spread of the *predicted* embeddings ``z_h`` across the action
  sequences of one state (root mean squared distance to their mean), averaged over
  states;
- ``true_action_spread``: the same spread for the *encodings of the frames actually
  reached* by playing those actions in the environment (walls included), that is what
  an exact predictor would output;
- ``state_spread``: the spread of the start encodings ``z_0`` across states, the scale
  of the latent space;
- ``ratio``: ``pred_action_spread / state_spread`` (0 when the action is ignored);
- ``true_ratio``: ``true_action_spread / state_spread``, the value ``ratio`` should reach;
- ``sensitivity``: ``pred_action_spread / true_action_spread``, about 1 for a predictor
  that moves as far as the agent does, 0 for one that ignores the action;
- ``alignment``: whether the predicted variation points the right way: the centred
  predictions and the centred true encodings (centred across the action sequences of a
  state) compared by ``sum <p, t> / sqrt(sum |p|^2 sum |t|^2)`` over states and actions;
  1 when the predictions move along the true encodings, 0 when the spread is unrelated
  to the actions played;
- ``position_spread``: spread of the reached positions across action sequences, in
  pixels, to read the horizon in the units of the arena.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from jepa_maze_lab.data import Trajectories
from jepa_maze_lab.env import MAX_STEP, Layout
from jepa_maze_lab.plan import LatentModel


@dataclass(frozen=True)
class SensitivityConfig:
    n_states: int = 256
    n_actions: int = 8
    horizons: tuple[int, ...] = (1, 4, 16)
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def random_actions(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Actions of the uniform random policy, float32 ``(*shape, 2)``."""
    heading = rng.uniform(0.0, 2 * np.pi, shape)
    length = rng.uniform(0.0, MAX_STEP, shape)
    return np.stack([np.cos(heading), np.sin(heading)], axis=-1).astype(np.float32) * length[..., None].astype(
        np.float32
    )


def play(layout: Layout, starts: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Positions reached by playing ``actions`` (B, H, 2) from ``starts`` (B, 2): (B, H, 2)."""
    pos = starts.astype(np.float64)
    out = np.empty(actions.shape[:2] + (2,))
    for t in range(actions.shape[1]):
        pos = layout.step(pos, actions[:, t].astype(np.float64))
        out[:, t] = pos
    return out


def alignment(pred: np.ndarray, true: np.ndarray, axis: int) -> float:
    """Cosine between ``pred`` and ``true`` once both are centred along ``axis``, pooled
    over every other axis; the last axis is the vector. NaN when either does not vary
    (no direction to compare)."""
    p = pred - pred.mean(axis=axis, keepdims=True)
    t = true - true.mean(axis=axis, keepdims=True)
    norm = np.sqrt((p**2).sum() * (t**2).sum())
    return float((p * t).sum() / norm) if norm > 0 else float("nan")


def spread(x: np.ndarray, axis: int) -> np.ndarray:
    """Root mean squared distance to the mean along ``axis``; the last axis is the vector."""
    centred = x - x.mean(axis=axis, keepdims=True)
    return np.sqrt((centred**2).sum(axis=-1).mean(axis=axis))


@torch.no_grad()
def _encode(model: LatentModel, obs: np.ndarray, device: torch.device, chunk: int = 1024) -> np.ndarray:
    flat = obs.reshape(-1, *obs.shape[-3:])
    out = [model.encode(torch.from_numpy(flat[i : i + chunk]).to(device)).cpu() for i in range(0, len(flat), chunk)]
    return torch.cat(out).numpy().reshape(*obs.shape[:-3], -1)


@torch.no_grad()
def action_sensitivity(
    model: LatentModel,
    traj: Trajectories,
    config: SensitivityConfig | None = None,
    device: str | torch.device = "cpu",
) -> dict:
    """The measures of the module docstring, per horizon, on start states drawn from
    ``traj`` (pass held-out trajectories). Deterministic given ``config.seed``."""
    config = config or SensitivityConfig()
    device = torch.device(device)
    if hasattr(model, "eval"):
        model.eval()
    rng = np.random.default_rng(config.seed)
    n, k, horizon = config.n_states, config.n_actions, max(config.horizons)
    layout = traj.layout
    starts = traj.sample(rng, n, 1)["positions"][:, 0].astype(np.float64)
    actions = random_actions(rng, (n, k, horizon))

    z0 = _encode(model, layout.render(starts), device)  # (n, D)
    z0_rep = torch.from_numpy(np.repeat(z0, k, axis=0)).to(device)
    pred = model.rollout(z0_rep, torch.from_numpy(actions.reshape(n * k, horizon, 2)).to(device))
    pred = pred.cpu().numpy().reshape(n, k, horizon, -1)

    reached = play(layout, np.repeat(starts, k, axis=0), actions.reshape(n * k, horizon, 2)).reshape(n, k, horizon, 2)
    state = float(spread(z0, axis=0))
    out: dict = {"config": config.to_dict(), "state_spread": state, "horizons": {}}
    for h in config.horizons:
        true_z = _encode(model, layout.render(reached[:, :, h - 1]), device)  # (n, k, D)
        pred_s = float(spread(pred[:, :, h - 1], axis=1).mean())
        true_s = float(spread(true_z, axis=1).mean())
        out["horizons"][str(h)] = {
            "pred_action_spread": pred_s,
            "true_action_spread": true_s,
            "ratio": pred_s / state,
            "true_ratio": true_s / state,
            "sensitivity": pred_s / true_s,
            "alignment": alignment(pred[:, :, h - 1], true_z, axis=1),
            "position_spread": float(spread(reached[:, :, h - 1], axis=1).mean()),
        }
    return out
