"""Latent MPPI planning, a goal-reaching benchmark and its success-rate evaluator.

**Planner.** PLDM (Sobal et al. 2025, section 3.4, eqs. 5 to 7) plans in the latent space
of its world model: encode the current observation and the goal observation, sample
action sequences around a nominal plan, unroll the predictor along each of them, score
every rollout by a cost on the predicted embeddings (by default the distance to the goal
embedding, summed over the horizon), and move the nominal plan towards the low-cost
samples with MPPI's exponential weights. The first action is executed, the plan is
shifted by one step (warm start), and planning starts again at the next step.

The cost is a parameter (:data:`Cost`), so another task can plan for another objective
with the same model, for instance by flipping its sign to flee from a target.

**Benchmark.** :func:`eval_pairs` draws start/goal pairs, a share of them on both sides
of the central wall (the agent must find the door) and the rest inside one room.
:func:`evaluate` runs any :data:`Policy` from every pair for a step budget and counts an
episode as a success once the agent comes within ``success_radius`` of the goal. With
``cross_fraction=1`` and ``n_pairs=200``, the pairs are exactly those of the first
evaluator of the GCBC / GCIQL baselines (same seed, same draw order), so their results
stay comparable.

A policy is any callable ``(obs, goal) -> action`` on a batch of running episodes:
``obs`` and ``goal`` are uint8 frames (B, 2, H, W) as :meth:`Layout.render` makes them,
the action is float (B, 2) in pixels. A policy with memory may also define
``reset(n)`` (called before the first step, with the number of episodes) and
``keep(mask)`` (called when episodes end, with a bool mask over the episodes of the last
call), so its state stays aligned with the episodes it is called on.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from jepa_maze_lab.env import MAX_STEP, Layout

Policy = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""``(obs uint8 (B, 2, H, W), goal uint8 (B, 2, H, W)) -> actions float (B, 2)``, in pixels."""

Cost = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
"""``(predictions (E, N, H, D), target (E, D)) -> costs (E, N)``: E episodes, N sampled
action sequences, H planned steps. Lower is better."""


class LatentModel(Protocol):
    """What the planner needs from a world model (:class:`WorldModel` provides it)."""

    def encode(self, obs: torch.Tensor) -> torch.Tensor: ...

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor: ...


def goal_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """PLDM's objective: squared distance to the target embedding, averaged over
    dimensions and summed over the planned steps."""
    return (pred - target[:, None, None, :]).pow(2).mean(dim=-1).sum(dim=-1)


# Planner.


@dataclass(frozen=True)
class MPPIConfig:
    """MPPI settings. Actions are planned in units of ``MAX_STEP`` (norm at most 1)."""

    horizon: int = 64
    """Planned steps. PLDM trains with 16 but plans Two-Rooms over up to 96; 16 cannot
    see the door from most of a room."""
    samples: int = 500
    """Sampled action sequences per episode and iteration (the nominal plan is one of them)."""
    iterations: int = 1
    """MPPI updates per environment step (PLDM: one, with a warm start)."""
    noise_std: float = 1.0
    """Standard deviation of the Gaussian perturbations, per action coordinate."""
    temperature: float = 0.02
    """MPPI temperature, applied to costs rescaled to [0, 1] within each episode."""
    chunk_steps: int = 256_000
    """Most predicted steps (rollouts x horizon) held in memory at once: episodes are
    unrolled and scored in groups under this bound (at least one episode per group)."""
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def clip_norm(a: torch.Tensor, max_norm: float = 1.0) -> torch.Tensor:
    """Scale down vectors of the last axis whose norm exceeds ``max_norm``."""
    norm = a.norm(dim=-1, keepdim=True)
    return a * torch.clamp(max_norm / norm.clamp_min(1e-12), max=1.0)


class MPPIPlanner:
    """Goal-reaching policy that plans with MPPI in the latent space of ``model``.

    One nominal plan per episode, kept from one step to the next (shifted by one step),
    so the planner is stateful: :func:`evaluate` calls :meth:`reset` and :meth:`keep`.
    """

    def __init__(
        self,
        model: LatentModel,
        config: MPPIConfig | None = None,
        cost: Cost = goal_distance,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model
        self.config = config or MPPIConfig()
        self.cost = cost
        self.device = torch.device(device)
        self.generator = torch.Generator(device="cpu").manual_seed(self.config.seed)
        self.plan: torch.Tensor | None = None
        """Nominal plans (E, H, 2), in units of ``MAX_STEP``."""

    def reset(self, n: int) -> None:
        self.plan = torch.zeros(n, self.config.horizon, 2, device=self.device)

    def keep(self, mask: np.ndarray) -> None:
        if self.plan is not None:
            self.plan = self.plan[torch.from_numpy(np.asarray(mask, dtype=bool)).to(self.device)]

    @torch.no_grad()
    def __call__(self, obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
        e = len(obs)
        if self.plan is None:
            self.reset(e)
        if len(self.plan) != e:
            raise ValueError(f"{e} episodes but {len(self.plan)} plans: call reset(n) and keep(mask)")
        z0 = self.model.encode(torch.from_numpy(obs).to(self.device))
        target = self.model.encode(torch.from_numpy(goal).to(self.device))
        for _ in range(self.config.iterations):
            self.plan = self._update(z0, target, self.plan)
        action = self.plan[:, 0] * MAX_STEP
        self.plan = torch.cat([self.plan[:, 1:], torch.zeros_like(self.plan[:, :1])], dim=1)
        return action.cpu().numpy().astype(np.float64)

    def _update(self, z0: torch.Tensor, target: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
        """One MPPI update of the nominal plans (E, H, 2)."""
        c = self.config
        e, n, h = len(plan), c.samples, c.horizon
        noise = torch.randn(e, n, h, 2, generator=self.generator) * c.noise_std
        noise[:, 0] = 0.0  # keep the nominal plan among the candidates
        actions = clip_norm(plan[:, None] + noise.to(self.device))
        costs = self._costs(z0, actions, target)  # (E, N)
        lo = costs.min(dim=1, keepdim=True).values
        hi = costs.max(dim=1, keepdim=True).values
        scaled = (costs - lo) / (hi - lo).clamp_min(1e-12)
        weights = torch.softmax(-scaled / c.temperature, dim=1)
        return clip_norm((weights[:, :, None, None] * actions).sum(dim=1))

    def _costs(self, z0: torch.Tensor, actions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Costs (E, N) of ``actions`` (E, N, H, 2), unrolled and scored by groups of
        episodes, so only one group's predictions (G, N, H, D) live at a time."""
        e, n, h, _ = actions.shape
        group = max(1, self.config.chunk_steps // (n * h))
        out = []
        for i in range(0, e, group):
            a = actions[i : i + group]
            g = len(a)
            z = z0[i : i + group, None].expand(g, n, -1).reshape(g * n, -1)
            pred = self.model.rollout(z, a.reshape(g * n, h, 2) * MAX_STEP)
            out.append(self.cost(pred.reshape(g, n, h, -1), target[i : i + group]))
        return torch.cat(out)


class RandomPolicy:
    """The floor: a uniform heading and a length uniform on [0, MAX_STEP] at every step,
    the random policy of the data collection."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
        n = len(obs)
        heading = self.rng.uniform(0.0, 2 * np.pi, n)
        length = self.rng.uniform(0.0, MAX_STEP, n)
        return np.stack([np.cos(heading), np.sin(heading)], axis=-1) * length[:, None]


# Benchmark and evaluation.


@dataclass(frozen=True)
class EvalConfig:
    """Start/goal pairs, a step budget and a success radius, in pixels."""

    n_pairs: int = 100
    cross_fraction: float = 0.5
    """Share of pairs whose start and goal lie in opposite rooms."""
    budget: int = 200
    """Steps per episode (PLDM's budget)."""
    success_radius: float = 3.0
    """An episode succeeds, and stops, once the agent is within this distance of the
    goal. Larger than ``MAX_STEP``, so a full step cannot jump over the disc; the same
    radius as the GCBC / GCIQL evaluator."""
    seed: int = 1234

    def __post_init__(self) -> None:
        if not 0.0 <= self.cross_fraction <= 1.0:
            raise ValueError("cross_fraction must be in [0, 1]")

    def to_dict(self) -> dict:
        return asdict(self)


def eval_pairs(layout: Layout, config: EvalConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Starts (n, 2), goals (n, 2) and a bool mask of the pairs that cross the wall.

    Crossing pairs come first: half start in the left room, half in the right room, goal
    in the other one. Then the same-room pairs, half in each room. Deterministic given
    the seed; the crossing pairs are drawn first, in the order of the baselines' evaluator.
    """
    rng = np.random.default_rng(config.seed)
    n_cross = round(config.cross_fraction * config.n_pairs)
    n_same = config.n_pairs - n_cross
    left, right = n_cross // 2, n_cross - n_cross // 2
    starts = [layout.sample_free(rng, left, room=-1), layout.sample_free(rng, right, room=1)]
    goals = [layout.sample_free(rng, left, room=1), layout.sample_free(rng, right, room=-1)]
    for room, k in ((-1, n_same // 2), (1, n_same - n_same // 2)):
        starts.append(layout.sample_free(rng, k, room=room))
        goals.append(layout.sample_free(rng, k, room=room))
    cross = np.arange(config.n_pairs) < n_cross
    return np.concatenate(starts), np.concatenate(goals), cross


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of a binomial proportion."""
    if n == 0:
        raise ValueError("no trial")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # The interval always contains p; rounding alone can leave a bound a hair on the
    # wrong side of it (high = 1 - 1e-16 at p = 1), so clamp to p, not only to [0, 1].
    return max(0.0, min(p, centre - half)), min(1.0, max(p, centre + half))


def evaluate(policy: Policy, layout: Layout, config: EvalConfig | None = None) -> dict:
    """Run ``policy`` from every start/goal pair for at most ``config.budget`` steps.

    All episodes advance together; an episode stops at its first step within
    ``success_radius`` of the goal. Returns the success rate with its 95 % Wilson
    interval, the rate on crossing and same-room pairs, one record per pair, and the
    positions ``paths`` (n_pairs, budget + 1, 2) as a numpy array.
    """
    config = config or EvalConfig()
    starts, goals, cross = eval_pairs(layout, config)
    goal_frames = layout.render(goals)
    pos = starts.copy()
    done = np.linalg.norm(pos - goals, axis=-1) <= config.success_radius
    steps = np.where(done, 0, -1)
    paths = np.repeat(pos[:, None], config.budget + 1, axis=1)
    active = ~done
    if hasattr(policy, "reset"):
        policy.reset(int(active.sum()))
    for step in range(1, config.budget + 1):
        if not active.any():
            break
        action = np.asarray(policy(layout.render(pos[active]), goal_frames[active]), dtype=np.float64)
        if action.shape != (active.sum(), 2):
            raise ValueError(f"policy returned shape {action.shape}, expected {(active.sum(), 2)}")
        pos[active] = layout.step(pos[active], action)
        paths[:, step:] = pos[:, None]
        reached = active & (np.linalg.norm(pos - goals, axis=-1) <= config.success_radius)
        steps[reached] = step
        if reached.any() and hasattr(policy, "keep"):
            policy.keep(~reached[active])
        done |= reached
        active = ~done

    final = np.linalg.norm(pos - goals, axis=-1)
    k, n = int(done.sum()), config.n_pairs
    low, high = wilson_interval(k, n)

    def rate(mask: np.ndarray) -> float | None:
        return float(done[mask].mean()) if mask.any() else None

    return {
        "success_rate": k / n,
        "ci95": [low, high],
        "successes": k,
        "n_pairs": n,
        "success_rate_cross": rate(cross),
        "success_rate_same_room": rate(~cross),
        "mean_steps_success": float(steps[done].mean()) if done.any() else None,
        "mean_final_distance": float(final.mean()),
        "eval_config": config.to_dict(),
        "pairs": [
            {
                "start": starts[i].round(3).tolist(),
                "goal": goals[i].round(3).tolist(),
                "cross": bool(cross[i]),
                "success": bool(done[i]),
                "steps": int(steps[i]) if done[i] else None,
                "final_distance": round(float(final[i]), 3),
            }
            for i in range(n)
        ],
        "paths": paths,
    }


def write_json(path: Path, obj: dict) -> None:
    """Write JSON through a temporary file in the same directory, then rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)
