"""Offline, reward-free Two-Rooms trajectories, collected as in PLDM (appendix C.1).

A dataset stores positions and commanded actions only; observations are rendered on the
fly by :meth:`Layout.render`, because 3M rendered frames would take about 25 GB.

Collection: a random start in the free space, then at every step a displacement whose
length is uniform on ``[0, MAX_STEP]``. A *good* trajectory turns its heading by a von
Mises angle (concentration ``kappa``) at every step, so it travels far; a *random* one
draws a fresh uniform heading at every step, so it dithers in place. ``good_fraction``
sets the mix (1.0 = PLDM's default data, 0.0 = uniform random policy).

A dataset may mix layouts (PLDM, section 4.8, trains on several maze layouts):
:func:`concat` joins datasets collected on different layouts, and every trajectory
keeps the index of the part it came from, so its frames are rendered with its own walls.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from jepa_maze_lab.env import MAX_STEP, Layout, render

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
    """``positions`` (N, T, 2) float32, ``actions`` (N, T-1, 2) float32, ``good`` (N,) bool.

    ``configs`` holds one collection config per part (one part per layout, a single one
    for a collected dataset) and ``part`` (N,) the part of each trajectory.
    """

    positions: np.ndarray
    actions: np.ndarray
    good: np.ndarray
    configs: tuple[CollectConfig, ...]
    part: np.ndarray

    def __post_init__(self) -> None:
        self.configs = tuple(self.configs)
        self.part = np.asarray(self.part, dtype=np.int16)
        if self.part.shape != self.good.shape:
            raise ValueError("part must give one index per trajectory")
        if len(self.part) and not 0 <= self.part.min() <= self.part.max() < len(self.configs):
            raise ValueError("part indexes a missing config")
        if len({c.layout.size for c in self.configs}) != 1:
            raise ValueError("every part must have the same arena size")
        self._walls = np.stack([c.layout.wall_image() for c in self.configs])

    @classmethod
    def single(cls, positions, actions, good, config: CollectConfig) -> Trajectories:
        """A dataset collected on one layout."""
        return cls(positions, actions, good, (config,), np.zeros(len(good), dtype=np.int16))

    @property
    def layouts(self) -> tuple[Layout, ...]:
        return tuple(c.layout for c in self.configs)

    @property
    def config(self) -> CollectConfig:
        """The collection config of a single-part dataset."""
        if len(self.configs) != 1:
            raise ValueError(f"the dataset has {len(self.configs)} parts: use configs")
        return self.configs[0]

    @property
    def layout(self) -> Layout:
        """The layout of a single-part dataset."""
        return self.config.layout

    def __len__(self) -> int:
        return len(self.positions)

    def subset(self, index: np.ndarray) -> Trajectories:
        """The trajectories at ``index``, with the same parts."""
        return Trajectories(
            self.positions[index], self.actions[index], self.good[index], self.configs, self.part[index]
        )

    def render(self, positions: np.ndarray, trajectory: np.ndarray) -> np.ndarray:
        """Frames uint8 (..., 2, S, S) of ``positions`` (..., 2), each drawn with the walls of
        the trajectory at the same place in ``trajectory`` (shape ``positions.shape[:-1]``)."""
        return render(positions, self._walls[self.part[trajectory]])

    def crossed(self) -> np.ndarray:
        """(N,) bool: the trajectory reaches the room opposite to its start."""
        out = np.zeros(len(self), dtype=bool)
        for k, layout in enumerate(self.layouts):
            mask = self.part == k
            out[mask] = crossed(layout, self.positions[mask])
        return out

    def stats(self) -> dict:
        n, t = self.positions.shape[:2]
        return {
            "trajectories": int(n),
            "length": int(t),
            "transitions": int(n * (t - 1)),
            "good_fraction": float(self.good.mean()),
            "crossed_fraction": float(self.crossed().mean()),
            "parts": len(self.configs),
        }

    def observations(self, index: int, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Rendered frames of one trajectory, uint8 (stop - start, 2, size, size)."""
        pos = self.positions[index, start:stop]
        return self.render(pos, np.full(pos.shape[:-1], index))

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
        obs = self.render(pos, np.broadcast_to(traj[:, None], steps.shape))
        return {"obs": obs, "actions": act, "positions": pos}

    def save(self, directory: Path) -> None:
        """Write ``trajectories.npz`` and ``meta.json``, each through a temporary file and a rename."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / f".{TRAJECTORIES}.tmp.npz"
        np.savez(tmp, positions=self.positions, actions=self.actions, good=self.good, part=self.part)
        os.replace(tmp, directory / TRAJECTORIES)
        meta = {"configs": [c.to_dict() for c in self.configs], "stats": self.stats()}
        tmp = directory / f".{META}.tmp"
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
        os.replace(tmp, directory / META)

    @classmethod
    def load(cls, directory: Path) -> Trajectories:
        directory = Path(directory)
        configs = read_configs(directory)
        with np.load(directory / TRAJECTORIES) as z:
            # Datasets written before parts existed have one part and no ``part`` array.
            part = z["part"] if "part" in z.files else np.zeros(len(z["good"]), dtype=np.int16)
            return cls(z["positions"], z["actions"], z["good"], configs, part)


def read_configs(directory: Path) -> tuple[CollectConfig, ...]:
    """The collection configs of a saved dataset, one per part, without loading its arrays.

    ``meta.json`` lists them under ``configs``; datasets written before parts existed
    hold a single one under ``config``.
    """
    meta = json.loads((Path(directory) / META).read_text())
    raw = meta["configs"] if "configs" in meta else [meta["config"]]
    return tuple(CollectConfig.from_dict(c) for c in raw)


def concat(sets: list[Trajectories]) -> Trajectories:
    """One dataset holding every trajectory of ``sets``, each keeping its own layout."""
    if not sets:
        raise ValueError("nothing to join")
    lengths = {s.positions.shape[1] for s in sets}
    if len(lengths) != 1:
        raise ValueError("every dataset must have the same trajectory length")
    configs, parts, offset = [], [], 0
    for s in sets:
        configs.extend(s.configs)
        parts.append(s.part + offset)
        offset += len(s.configs)
    return Trajectories(
        np.concatenate([s.positions for s in sets]),
        np.concatenate([s.actions for s in sets]),
        np.concatenate([s.good for s in sets]),
        tuple(configs),
        np.concatenate(parts),
    )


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

    return Trajectories.single(pos.astype(np.float32), act.astype(np.float32), good, config)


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
