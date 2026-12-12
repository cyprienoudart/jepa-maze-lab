"""Offline, reward-free Two-Rooms trajectories, collected as in PLDM (appendix C.1).

A dataset stores positions and commanded actions only; observations are rendered on the
fly by :meth:`Layout.render`, because 3M rendered frames would take about 25 GB.

Collection: a start in the free space, then at every step a displacement whose length is
uniform on ``[0, MAX_STEP]``. A *good* trajectory turns its heading by a von Mises angle
(concentration ``kappa``) at every step, so it travels far; a *random* one draws a fresh
uniform heading at every step, so it dithers in place. ``good_fraction`` sets the mix
(1.0 = PLDM's default data, 0.0 = uniform random policy).

As in PLDM's official generator (``cross_wall_rate`` in ``pldm_envs/wall``), a share
``door_fraction`` of the good trajectories is built around the door: a point drawn in
the doorway, a random step at which the trajectory is planned to be there, and two von
Mises walks leaving it on either side, the start being placed so the planned path goes
through that point. Walls still stop the agent, so only about half of them actually
pass; without them barely one trajectory in ten would change rooms.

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
    door_fraction: float = 0.6
    """Share of the good trajectories planned through a point of the doorway (PLDM's
    ``cross_wall_rate``, 0.6 in its Two-Rooms configs)."""
    confine: bool = False
    """Keep only trajectories that never leave their starting room (rejection sampling)."""
    seed: int = 0
    layout: Layout = field(default_factory=Layout)

    def __post_init__(self) -> None:
        if self.length < 2:
            raise ValueError("length must be at least 2")
        if not 0.0 <= self.good_fraction <= 1.0:
            raise ValueError("good_fraction must be in [0, 1]")
        if not 0.0 <= self.door_fraction <= 1.0:
            raise ValueError("door_fraction must be in [0, 1]")
        if self.n_transitions < self.length - 1:
            raise ValueError("n_transitions must cover at least one trajectory")

    @property
    def n_trajectories(self) -> int:
        return math.ceil(self.n_transitions / (self.length - 1))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> CollectConfig:
        # Datasets saved before door_fraction existed were collected without door trajectories.
        return cls(**{"door_fraction": 0.0, **d, "layout": Layout(**d["layout"])})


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


def dataset_layout(directory: Path) -> Layout:
    """The layout of a saved single-layout dataset, read from ``meta.json`` alone."""
    configs = read_configs(directory)
    if len(configs) != 1:
        raise ValueError(f"{directory} mixes {len(configs)} layouts: no single layout")
    return configs[0].layout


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
    door = np.zeros(n, dtype=bool)
    good_idx = np.flatnonzero(good)
    door[rng.permutation(good_idx)[: round(config.door_fraction * len(good_idx))]] = True

    if not config.confine:
        pos, act = _rollout(config, rng, good, door)
    else:
        pos = np.empty((n, config.length, 2))
        act = np.empty((n, config.length - 1, 2))
        filled = np.zeros(n, dtype=bool)
        while not filled.all():
            todo = np.flatnonzero(~filled)
            p, a = _rollout(config, rng, good[todo], door[todo])
            rooms = config.layout.room(p)
            stay = (rooms == rooms[:, :1]).all(axis=1)
            keep = todo[stay]
            pos[keep], act[keep] = p[stay], a[stay]
            filled[keep] = True

    return Trajectories.single(pos.astype(np.float32), act.astype(np.float32), good, config)


def _rollout(
    config: CollectConfig, rng: np.random.Generator, good: np.ndarray, door: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """One batch of trajectories: ``good[i]`` chooses the policy of trajectory ``i``, and
    ``door[i]`` (a subset of ``good``) plans it through the doorway."""
    n, steps = len(good), config.length - 1
    start = config.layout.sample_free(rng, n)
    heading_good = rng.uniform(0.0, 2 * np.pi, n)[:, None] + _turns(config, rng, n)
    heading_random = rng.uniform(0.0, 2 * np.pi, (n, steps))
    heading = np.where(good[:, None], heading_good, heading_random)
    act = _displacements(rng, heading)
    if door.any():
        start[door], act[door] = _door_plans(config, rng, int(door.sum()))

    pos = np.empty((n, config.length, 2))
    pos[:, 0] = start
    for t in range(steps):
        pos[:, t + 1] = config.layout.step(pos[:, t], act[:, t])
    return pos, act


def _turns(config: CollectConfig, rng: np.random.Generator, n: int) -> np.ndarray:
    """Cumulated von Mises heading changes (n, steps), the first one zero."""
    turns = rng.vonmises(0.0, config.kappa, (n, config.length - 1))
    turns[:, 0] = 0.0
    return np.cumsum(turns, axis=1)


def _displacements(rng: np.random.Generator, heading: np.ndarray) -> np.ndarray:
    """Actions along ``heading`` (..., steps) with lengths uniform on [0, MAX_STEP]."""
    norm = rng.uniform(0.0, MAX_STEP, heading.shape)
    return np.stack([np.cos(heading), np.sin(heading)], axis=-1) * norm[..., None]


def _door_plans(config: CollectConfig, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Starts (n, 2) and actions (n, steps, 2) of trajectories planned through the doorway.

    A point is drawn in the doorway (across the wall's width, and along the door from a
    normal of std 1.4 px truncated to the door, as PLDM does), with a step ``k`` uniform
    in ``[0, steps]``. The trajectory crosses the wall in a direction drawn within 45
    degrees of the wall's normal, either way: a von Mises walk leaves the point forwards
    from step ``k``, another one backwards, which, reversed, gives the ``k`` actions that
    lead to it. The start is where those ``k`` actions come from, clamped to the arena;
    a start that is not inside a room (in a wall or in the doorway) is drawn again, so
    every trajectory starts in a room as with :meth:`Layout.sample_free`.
    """
    lay, steps = config.layout, config.length - 1
    start = np.empty((n, 2))
    act = np.empty((n, steps, 2))
    lo, hi = lay.free_box
    todo = np.arange(n)
    while len(todo):
        m = len(todo)
        half_wall, half_door = lay.wall_width // 2, lay.door_width // 2
        x = rng.uniform(lay.wall_x - half_wall, lay.wall_x + half_wall, m)
        y = _truncated_normal(rng, lay.door_y, 1.4, half_door, m)
        k = rng.integers(0, steps + 1, m)
        cross = rng.choice([0.0, np.pi], m) + rng.uniform(-np.pi / 4, np.pi / 4, m)
        forward = _displacements(rng, cross[:, None] + _turns(config, rng, m))
        backward = _displacements(rng, cross[:, None] + np.pi + _turns(config, rng, m))
        # Action j is -backward[k - 1 - j] before the door (j < k), forward[j - k] after.
        j = np.arange(steps)[None, :]
        before = j < k[:, None]
        rows = np.arange(m)[:, None]
        a = np.where(
            before[..., None],
            -backward[rows, np.clip(k[:, None] - 1 - j, 0, steps - 1)],
            forward[rows, np.clip(j - k[:, None], 0, steps - 1)],
        )
        s = np.stack([x, y], axis=-1) - (a * before[..., None]).sum(axis=1)
        s = np.clip(s, lo, hi)
        ok = lay.is_free(s) & (lay.room(s) != 0)
        start[todo[ok]], act[todo[ok]] = s[ok], a[ok]
        todo = todo[~ok]
    return start, act


def _truncated_normal(rng: np.random.Generator, mean: float, std: float, half_width: float, n: int) -> np.ndarray:
    """``n`` draws of a normal truncated to ``[mean - half_width, mean + half_width]``."""
    out = np.empty(n)
    todo = np.arange(n)
    while len(todo):
        v = rng.normal(mean, std, len(todo))
        ok = np.abs(v - mean) <= half_width
        out[todo[ok]] = v[ok]
        todo = todo[~ok]
    return out
