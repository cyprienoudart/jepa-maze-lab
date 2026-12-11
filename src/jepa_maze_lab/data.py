"""Offline, reward-free Two-Rooms trajectories, collected as in PLDM (appendix C.1).

A dataset stores positions and commanded actions only; observations are rendered on the
fly by :meth:`Layout.render`, because 3M rendered frames would take about 25 GB.

Collection: a random start in the free space, then at every step a displacement whose
length is uniform on ``[0, MAX_STEP]``. A *good* trajectory turns its heading by a von
Mises angle (concentration ``kappa``) at every step, so it travels far; a *random* one
draws a fresh uniform heading at every step, so it dithers in place. ``good_fraction``
sets the mix (1.0 = PLDM's default data, 0.0 = uniform random policy).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from jepa_maze_lab.env import MAX_STEP, Layout

TRAJECTORIES = "trajectories.npz"
META = "meta.json"


@dataclass(frozen=True)
class CollectConfig:
    """Everything that defines a dataset; equal configs give identical datasets."""

    n_transitions: int = 3_000_000
    length: int = 91
    """Positions per trajectory (``length - 1`` actions)."""
    good_fraction: float = 1.0
    kappa: float = 5.0
    confine: bool = False
    """Keep only trajectories that never leave their starting room (rejection sampling)."""
    seed: int = 0
    layout: Layout = field(default_factory=Layout)

    def __post_init__(self) -> None:
        if self.length < 2:
            raise ValueError("length must be at least 2")
        if not 0.0 <= self.good_fraction <= 1.0:
            raise ValueError("good_fraction must be in [0, 1]")
        if self.n_transitions < self.length - 1:
            raise ValueError("n_transitions must cover at least one trajectory")

    @property
    def n_trajectories(self) -> int:
        return math.ceil(self.n_transitions / (self.length - 1))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> CollectConfig:
        return cls(**{**d, "layout": Layout(**d["layout"])})


@dataclass
class Trajectories:
    """``positions`` (N, T, 2) float32, ``actions`` (N, T-1, 2) float32, ``good`` (N,) bool."""

    positions: np.ndarray
    actions: np.ndarray
    good: np.ndarray
    config: CollectConfig

    @property
    def layout(self) -> Layout:
        return self.config.layout

    def __len__(self) -> int:
        return len(self.positions)

    def crossed(self) -> np.ndarray:
        """(N,) bool: the trajectory reaches the room opposite to its start."""
        return crossed(self.layout, self.positions)

    def stats(self) -> dict:
        n, t = self.positions.shape[:2]
        return {
            "trajectories": int(n),
            "length": int(t),
            "transitions": int(n * (t - 1)),
            "good_fraction": float(self.good.mean()),
            "crossed_fraction": float(self.crossed().mean()),
        }

    def observations(self, index: int, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Rendered frames of one trajectory, uint8 (stop - start, 2, size, size)."""
        return self.layout.render(self.positions[index, start:stop])

    def sample(self, rng: np.random.Generator, batch: int, length: int) -> dict[str, np.ndarray]:
        """Random sub-trajectories of ``length`` frames: ``obs`` uint8 (B, L, 2, H, W),
        ``actions`` float32 (B, L-1, 2), ``positions`` float32 (B, L, 2)."""
        n, t = self.positions.shape[:2]
        if not 1 <= length <= t:
            raise ValueError(f"length must be in [1, {t}]")
        traj = rng.integers(0, n, batch)
        start = rng.integers(0, t - length + 1, batch)
        steps = start[:, None] + np.arange(length)
        pos = self.positions[traj[:, None], steps]
        act = self.actions[traj[:, None], steps[:, :-1]]
        return {"obs": self.layout.render(pos), "actions": act, "positions": pos}

    def save(self, directory: Path) -> None:
        """Write ``trajectories.npz`` and ``meta.json``, each through a temporary file and a rename."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / f".{TRAJECTORIES}.tmp.npz"
        np.savez(tmp, positions=self.positions, actions=self.actions, good=self.good)
        os.replace(tmp, directory / TRAJECTORIES)
        meta = {"config": self.config.to_dict(), "stats": self.stats()}
        tmp = directory / f".{META}.tmp"
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
        os.replace(tmp, directory / META)

    @classmethod
    def load(cls, directory: Path) -> Trajectories:
        directory = Path(directory)
        meta = json.loads((directory / META).read_text())
        with np.load(directory / TRAJECTORIES) as z:
            return cls(z["positions"], z["actions"], z["good"], CollectConfig.from_dict(meta["config"]))


def crossed(layout: Layout, positions: np.ndarray) -> np.ndarray:
    """(N,) bool: some position of the trajectory lies in the room opposite to its start."""
    rooms = layout.room(positions)
    return (rooms == -rooms[:, :1]).any(axis=1)


def collect(config: CollectConfig) -> Trajectories:
    """Roll out ``config.n_trajectories`` trajectories; deterministic given the config."""
    rng = np.random.default_rng(config.seed)
    n = config.n_trajectories
    good = np.zeros(n, dtype=bool)
    good[: round(config.good_fraction * n)] = True
    good = rng.permutation(good)

    if not config.confine:
        pos, act = _rollout(config, rng, good)
    else:
        pos = np.empty((n, config.length, 2))
        act = np.empty((n, config.length - 1, 2))
        filled = np.zeros(n, dtype=bool)
        while not filled.all():
            todo = np.flatnonzero(~filled)
            p, a = _rollout(config, rng, good[todo])
            rooms = config.layout.room(p)
            stay = (rooms == rooms[:, :1]).all(axis=1)
            keep = todo[stay]
            pos[keep], act[keep] = p[stay], a[stay]
            filled[keep] = True

    return Trajectories(pos.astype(np.float32), act.astype(np.float32), good, config)


def _rollout(config: CollectConfig, rng: np.random.Generator, good: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One batch of trajectories, ``good[i]`` choosing the policy of trajectory ``i``."""
    n, steps = len(good), config.length - 1
    pos = np.empty((n, config.length, 2))
    pos[:, 0] = config.layout.sample_free(rng, n)

    turns = rng.vonmises(0.0, config.kappa, (n, steps))
    turns[:, 0] = 0.0
    heading_good = rng.uniform(0.0, 2 * np.pi, n)[:, None] + np.cumsum(turns, axis=1)
    heading_random = rng.uniform(0.0, 2 * np.pi, (n, steps))
    heading = np.where(good[:, None], heading_good, heading_random)
    norm = rng.uniform(0.0, MAX_STEP, (n, steps))
    act = np.stack([np.cos(heading), np.sin(heading)], axis=-1) * norm[..., None]

    for t in range(steps):
        pos[:, t + 1] = config.layout.step(pos[:, t], act[:, t])
    return pos, act
