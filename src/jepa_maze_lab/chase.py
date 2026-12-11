"""A new task without retraining: flee a pursuer (PLDM, Sobal et al. 2025, section 4.6).

A pursuer starts somewhere in Two-Rooms and walks along the shortest path to the agent,
at a set speed in pixels per step (the agent moves up to ``MAX_STEP`` = 2.45). The agent must
keep away from it: an episode survives when the distance never falls to
``capture_radius`` (1.4 px, as in the paper) or below during ``steps`` steps (100).

The world model is the one trained for goal reaching, used as is. Only the planner's cost
changes: the pursuer's current position is rendered as an observation and passed as the
"goal", and :func:`flee_cost` maximises the latent distance to it instead of minimising
it, so :class:`~jepa_maze_lab.plan.MPPIPlanner` flees with no other change.

A chase policy has the planner's interface: ``(obs, pursuer_obs) -> action``, with
uint8 frames (B, 2, H, W) as :meth:`Layout.render` makes them and actions (B, 2) in
pixels; ``reset(n)`` and ``keep(mask)`` are honoured as in :func:`plan.evaluate`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from jepa_maze_lab.env import _entry, MAX_STEP, Layout
from jepa_maze_lab.plan import Policy, goal_distance, wilson_interval

CORNER_OFFSET = 0.5
"""Distance, in pixels along each axis, between a door corner and the waypoint placed
next to it in free space; the pursuer turns around the corner at that waypoint."""


def flee_cost(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """PLDM's goal cost with its sign flipped: the further the predicted embeddings from
    the target (the pursuer), the lower the cost. Shapes as :data:`plan.Cost`."""
    return -goal_distance(pred, target)


# Pursuer: shortest paths in Two-Rooms.


def door_waypoints(layout: Layout) -> np.ndarray:
    """The four corners of the door, each moved ``CORNER_OFFSET`` into free space, (4, 2).

    Free space is a box minus two rectangles, so a shortest path is a polyline whose
    inner vertices are corners of the rectangles that face the door; the other corners
    lie on the border and are never on a shortest path.
    """
    d = CORNER_OFFSET
    return np.array(
        [
            [layout.wall_left - d, layout.door_low + d],
            [layout.wall_left - d, layout.door_high - d],
            [layout.wall_right + d, layout.door_low + d],
            [layout.wall_right + d, layout.door_high - d],
        ]
    )


def visible(layout: Layout, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """True where the segment ``a -> b`` does not enter the central wall; shape (..., 2) each."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    clear = np.ones(a.shape[:-1], dtype=bool)
    for block in layout.wall_blocks():
        t, _ = _entry(a, b - a, block)
        clear &= ~np.isfinite(t)
    return clear


def next_waypoint(layout: Layout, src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First point to head for on a shortest path from ``src`` to ``dst`` (n, 2), and the
    length of that path (n,).

    Visibility graph on the four door waypoints plus ``dst``, closed by Floyd-Warshall,
    then the best first hop among the nodes ``src`` sees.
    """
    src, dst = np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)
    n = len(src)
    nodes = np.concatenate([np.broadcast_to(door_waypoints(layout), (n, 4, 2)), dst[:, None]], axis=1)  # (n, 5, 2)
    a, b = nodes[:, :, None], nodes[:, None, :]
    dist = np.where(visible(layout, a, b), np.linalg.norm(a - b, axis=-1), np.inf)  # (n, 5, 5)
    for k in range(5):
        dist = np.minimum(dist, dist[:, :, k : k + 1] + dist[:, k : k + 1, :])
    to_dst = dist[:, :, 4]  # (n, 5): shortest length from each node to dst
    gap = np.linalg.norm(nodes - src[:, None], axis=-1)
    # A waypoint the source already stands on is not a hop (it would tie with the real
    # next hop and stall the pursuer there); dst itself stays a valid hop.
    usable = visible(layout, src[:, None], nodes) & ((gap > 1e-9) | (np.arange(5) == 4))
    hop = np.where(usable, gap + to_dst, np.inf)
    best = hop.argmin(axis=1)
    return nodes[np.arange(n), best], hop[np.arange(n), best]


def pursue(layout: Layout, pursuer: np.ndarray, target: np.ndarray, distance: float) -> np.ndarray:
    """Move every pursuer by ``distance`` pixels along its shortest path to ``target``,
    stopping on the target if it is closer. Shapes (n, 2)."""
    pos = np.asarray(pursuer, dtype=np.float64).copy()
    left = np.full(len(pos), float(distance))
    for _ in range(3):  # a shortest path has at most two inner vertices
        moving = left > 1e-12
        if not moving.any():
            break
        way, _ = next_waypoint(layout, pos[moving], target[moving])
        gap = way - pos[moving]
        length = np.linalg.norm(gap, axis=-1)
        step = np.minimum(left[moving], length)
        pos[moving] += gap * (step / np.maximum(length, 1e-12))[:, None]
        left[moving] -= step
        left[moving] = np.where(length <= step, left[moving], 0.0)
    return pos


# Baselines.


def positions(obs: np.ndarray) -> np.ndarray:
    """Agent positions (B, 2) as (x, y), the centroid of the agent channel of frames (B, 2, H, W)."""
    agent = obs[:, 0].astype(np.float64)
    idx = np.arange(agent.shape[-1], dtype=np.float64)
    mass = agent.sum(axis=(1, 2))
    return np.stack([(agent.sum(axis=1) * idx).sum(axis=1) / mass, (agent.sum(axis=2) * idx).sum(axis=1) / mass], -1)


class StraightFlee:
    """Full step straight away from the pursuer, read from the frames; blind to walls."""

    def __call__(self, obs: np.ndarray, pursuer_obs: np.ndarray) -> np.ndarray:
        away = positions(obs) - positions(pursuer_obs)
        return away / np.maximum(np.linalg.norm(away, axis=-1, keepdims=True), 1e-12) * MAX_STEP


class StayPut:
    """No action: how long the pursuer takes to reach a still agent."""

    def __call__(self, obs: np.ndarray, pursuer_obs: np.ndarray) -> np.ndarray:
        return np.zeros((len(obs), 2))


# Evaluation.


@dataclass(frozen=True)
class ChaseConfig:
    """Episodes of the chase task, in pixels and steps."""

    n_episodes: int = 100
    steps: int = 100
    """Steps to survive (PLDM: 100)."""
    capture_radius: float = 1.4
    """The pursuer catches the agent once their distance is at most this (PLDM: 1.4 px)."""
    speed: float = 1.0
    """Pursuer step, in pixels (the agent moves up to ``MAX_STEP`` = 2.45)."""
    min_start_distance: float = 10.0
    """Agent and pursuer start at least this far apart (straight-line distance)."""
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def chase_starts(layout: Layout, config: ChaseConfig) -> tuple[np.ndarray, np.ndarray]:
    """Agent and pursuer starts (n, 2), uniform in free space, at least
    ``min_start_distance`` apart. Deterministic given the seed, whatever the speed."""
    rng = np.random.default_rng(config.seed)
    agent = np.empty((config.n_episodes, 2))
    pursuer = np.empty((config.n_episodes, 2))
    filled = 0
    while filled < config.n_episodes:
        k = config.n_episodes - filled
        a, p = layout.sample_free(rng, 2 * k), layout.sample_free(rng, 2 * k)
        ok = np.linalg.norm(a - p, axis=-1) >= config.min_start_distance
        a, p = a[ok][:k], p[ok][:k]
        agent[filled : filled + len(a)], pursuer[filled : filled + len(p)] = a, p
        filled += len(a)
    return agent, pursuer


def chase(policy: Policy, layout: Layout, config: ChaseConfig | None = None) -> dict:
    """Run ``policy`` against the pursuer from every start for ``config.steps`` steps.

    Each step, the policy sees its frame and the pursuer's frame and moves; then the
    pursuer moves ``speed`` pixels along its shortest path to the agent's new
    position. The agent is caught, and its episode stops, as soon as the distance is at
    most ``capture_radius`` after either move. Returns the survival rate with its 95 %
    Wilson interval, the mean number of steps survived, one record per episode, and the
    positions ``agent_paths`` and ``pursuer_paths`` (n, steps + 1, 2) as numpy arrays.
    """
    config = config or ChaseConfig()
    agent, pursuer = chase_starts(layout, config)
    n = config.n_episodes
    caught_at = np.full(n, -1)
    agent_paths = np.repeat(agent[:, None], config.steps + 1, axis=1)
    pursuer_paths = np.repeat(pursuer[:, None], config.steps + 1, axis=1)
    active = np.ones(n, dtype=bool)
    if hasattr(policy, "reset"):
        policy.reset(n)
    for step in range(1, config.steps + 1):
        if not active.any():
            break
        action = np.asarray(policy(layout.render(agent[active]), layout.render(pursuer[active])), dtype=np.float64)
        if action.shape != (active.sum(), 2):
            raise ValueError(f"policy returned shape {action.shape}, expected {(active.sum(), 2)}")
        agent[active] = layout.step(agent[active], action)
        near = np.linalg.norm(agent - pursuer, axis=-1) <= config.capture_radius
        pursuer[active] = pursue(layout, pursuer[active], agent[active], config.speed)
        near |= np.linalg.norm(agent - pursuer, axis=-1) <= config.capture_radius
        agent_paths[:, step:] = agent[:, None]
        pursuer_paths[:, step:] = pursuer[:, None]
        caught = active & near
        caught_at[caught] = step
        if caught.any() and hasattr(policy, "keep"):
            policy.keep(~caught[active])
        active &= ~caught

    survived = caught_at < 0
    survival = np.where(survived, config.steps, caught_at)
    final = np.linalg.norm(agent - pursuer, axis=-1)
    k = int(survived.sum())
    low, high = wilson_interval(k, n)
    return {
        "survival_rate": k / n,
        "ci95": [low, high],
        "survivors": k,
        "n_episodes": n,
        "mean_steps_survived": float(survival.mean()),
        "mean_final_distance_survivors": float(final[survived].mean()) if survived.any() else None,
        "chase_config": config.to_dict(),
        "episodes": [
            {
                "agent_start": agent_paths[i, 0].round(3).tolist(),
                "pursuer_start": pursuer_paths[i, 0].round(3).tolist(),
                "survived": bool(survived[i]),
                "caught_at": int(caught_at[i]) if not survived[i] else None,
                "final_distance": round(float(final[i]), 3),
            }
            for i in range(n)
        ],
        "agent_paths": agent_paths,
        "pursuer_paths": pursuer_paths,
    }
