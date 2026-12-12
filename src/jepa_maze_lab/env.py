"""Two-Rooms: a point mass seen from above, two rooms joined by a door.

Coordinates are continuous, in pixels: pixel ``i`` covers ``[i - 0.5, i + 0.5]`` and
``(x, y)`` is (column, row). The arena is a square of ``size`` pixels with a one-pixel
border wall; a vertical wall of ``wall_width`` pixels, centred on column ``wall_x``,
splits it in two rooms, except for a door of ``door_width`` pixels centred on row
``door_y``.

Dynamics follow PLDM (Sobal et al. 2025, appendix C.1): an action is a 2D displacement
of norm at most ``MAX_STEP``, with no momentum; a move that would enter a wall stops at
the wall. Every function is batched over a leading axis and written with numpy only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

MAX_STEP = 2.45
"""Largest norm of an action (PLDM, appendix C.1)."""

DOT_STD = 1.3
"""Standard deviation, in pixels, of the Gaussian blob that draws the agent."""

_BACKOFF = 1e-4
"""Distance, in pixels, given back when a move hits a wall, so the agent stays strictly
outside it (larger than float32 rounding, so stored positions stay outside too)."""


@dataclass(frozen=True)
class Layout:
    """Geometry of a Two-Rooms arena, in pixels. Defaults match PLDM's fixed layout."""

    size: int = 64
    border: int = 5
    wall_x: int = 32
    wall_width: int = 3
    door_y: int = 10
    door_width: int = 9

    def __post_init__(self) -> None:
        if self.wall_width % 2 != 1 or self.door_width % 2 != 1:
            raise ValueError("wall_width and door_width must be odd (centred on a pixel)")
        lo, hi = self.free_box
        if not (lo < self.wall_left and self.wall_right < hi):
            raise ValueError("the central wall must lie strictly inside the arena")
        if not (lo <= self.door_low and self.door_high <= hi):
            raise ValueError("the door must lie inside the arena")

    # Geometry, in continuous coordinates.

    @property
    def free_box(self) -> tuple[float, float]:
        """Bounds ``(lo, hi)`` of the space inside the border wall, the same on both axes."""
        return self.border - 0.5, self.size - self.border - 0.5

    @property
    def wall_left(self) -> float:
        return self.wall_x - self.wall_width // 2 - 0.5

    @property
    def wall_right(self) -> float:
        return self.wall_x + self.wall_width // 2 + 0.5

    @property
    def door_low(self) -> float:
        return self.door_y - self.door_width // 2 - 0.5

    @property
    def door_high(self) -> float:
        return self.door_y + self.door_width // 2 + 0.5

    def wall_blocks(self) -> np.ndarray:
        """The two pieces of the central wall, as rectangles ``(x0, x1, y0, y1)``, shape (2, 4)."""
        lo, hi = self.free_box
        return np.array(
            [
                [self.wall_left, self.wall_right, lo, self.door_low],
                [self.wall_left, self.wall_right, self.door_high, hi],
            ]
        )

    def to_dict(self) -> dict:
        return asdict(self)

    # State queries.

    def room(self, pos: np.ndarray) -> np.ndarray:
        """-1 in the left room, +1 in the right room, 0 inside the doorway. Shape ``pos.shape[:-1]``."""
        x = pos[..., 0]
        return np.where(x < self.wall_left, -1, np.where(x > self.wall_right, 1, 0)).astype(np.int8)

    def is_free(self, pos: np.ndarray) -> bool | np.ndarray:
        """True where the point is inside the arena and outside the walls (boundaries count as free)."""
        lo, hi = self.free_box
        x, y = pos[..., 0], pos[..., 1]
        inside = (x >= lo) & (x <= hi) & (y >= lo) & (y <= hi)
        in_wall = np.zeros_like(inside)
        for x0, x1, y0, y1 in self.wall_blocks():
            in_wall |= (x > x0) & (x < x1) & (y > y0) & (y < y1)
        return inside & ~in_wall

    def sample_free(self, rng: np.random.Generator, n: int, room: int | None = None) -> np.ndarray:
        """``n`` positions drawn uniformly in the free space (``room`` -1 or +1 restricts to one room)."""
        lo, hi = self.free_box
        x_lo = {None: lo, -1: lo, 1: self.wall_right}[room]
        x_hi = {None: hi, -1: self.wall_left, 1: hi}[room]
        out = np.empty((n, 2))
        filled = 0
        while filled < n:
            k = n - filled
            cand = np.stack([rng.uniform(x_lo, x_hi, 2 * k), rng.uniform(lo, hi, 2 * k)], axis=-1)
            cand = cand[(self.room(cand) != 0) & self.is_free(cand)][:k]
            out[filled : filled + len(cand)] = cand
            filled += len(cand)
        return out

    # Dynamics.

    def step(self, pos: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Move every agent by its action; a move that would enter a wall stops at the wall.

        ``pos`` and ``action`` have shape (..., 2). Actions longer than ``MAX_STEP`` are
        scaled down to it. The move is cut at the first wall the segment meets (border or
        central wall), found exactly by clipping the segment against each rectangle.
        """
        pos = np.asarray(pos, dtype=np.float64)
        action = clip_action(np.asarray(action, dtype=np.float64))
        # First wall met: time of contact and speed along that wall's normal.
        t_hit = np.ones(pos.shape[:-1])
        normal_speed = np.full(pos.shape[:-1], np.inf)

        def keep_first(t: np.ndarray, speed: np.ndarray) -> None:
            nonlocal t_hit, normal_speed
            first = t < t_hit
            t_hit = np.where(first, t, t_hit)
            normal_speed = np.where(first, speed, normal_speed)

        # Border: the segment must stay inside the free box.
        lo, hi = self.free_box
        for axis in range(2):
            p, a = pos[..., axis], action[..., axis]
            with np.errstate(divide="ignore", invalid="ignore"):
                t_axis = np.where(a > 0, (hi - p) / a, np.where(a < 0, (lo - p) / a, np.inf))
            keep_first(t_axis, np.abs(a))

        # Central wall: entry time of the segment into the open interior of each block.
        for block in self.wall_blocks():
            keep_first(*_entry(pos, action, block))

        # Stop _BACKOFF short of the wall, measured along its normal, so the agent stays
        # strictly outside it even after rounding to float32.
        backoff = np.where(t_hit < 1, _BACKOFF / normal_speed, 0.0)
        t_stop = np.clip(t_hit - backoff, 0.0, 1.0)
        return pos + t_stop[..., None] * action

    # Rendering.

    def wall_image(self) -> np.ndarray:
        """The walls channel, uint8 (size, size), 255 on walls."""
        idx = np.arange(self.size)
        cols, rows = np.meshgrid(idx, idx, indexing="xy")
        # The border wall is the one-pixel ring just outside the free box.
        b0, b1 = self.border - 1, self.size - self.border
        inside = (rows >= b0) & (rows <= b1) & (cols >= b0) & (cols <= b1)
        ring = inside & ((rows == b0) | (rows == b1) | (cols == b0) | (cols == b1))
        central = inside & (cols > self.wall_left) & (cols < self.wall_right)
        central &= ~((rows > self.door_low) & (rows < self.door_high))
        return ((ring | central) * 255).astype(np.uint8)

    def render(self, pos: np.ndarray) -> np.ndarray:
        """Observations for positions of shape (..., 2): uint8 (..., 2, size, size), channels (agent, walls)."""
        return render(pos, self.wall_image())


def render(pos: np.ndarray, walls: np.ndarray) -> np.ndarray:
    """Observations uint8 (..., 2, S, S) for positions (..., 2), channels (agent, walls).

    ``walls`` is a walls channel uint8 (S, S), or one per position (..., S, S), so a batch
    can mix layouts of the same size.
    """
    pos = np.asarray(pos, dtype=np.float64)
    lead, size = pos.shape[:-1], walls.shape[-1]
    flat = pos.reshape(-1, 2)
    idx = np.arange(size, dtype=np.float64)
    gx = np.exp(-((idx[None, :] - flat[:, :1]) ** 2) / (2 * DOT_STD**2))  # (n, cols)
    gy = np.exp(-((idx[None, :] - flat[:, 1:]) ** 2) / (2 * DOT_STD**2))  # (n, rows)
    agent = np.clip(gy[:, :, None] * gx[:, None, :] * 255.0, 0, 255).astype(np.uint8)
    walls = np.broadcast_to(walls, (*lead, size, size)).reshape(agent.shape)
    obs = np.stack([agent, walls], axis=1)
    return obs.reshape(*lead, 2, size, size)


def clip_action(action: np.ndarray) -> np.ndarray:
    """Scale down actions whose norm exceeds ``MAX_STEP``; shape (..., 2)."""
    norm = np.linalg.norm(action, axis=-1, keepdims=True)
    scale = np.minimum(1.0, MAX_STEP / np.maximum(norm, 1e-12))
    return action * scale


def _entry(pos: np.ndarray, action: np.ndarray, block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """When ``pos + t * action`` enters the open rectangle ``block``, and its speed along
    the normal of the face it crosses. Time in [0, 1), +inf if it never enters.

    Slab method: on each axis the segment is strictly inside ``(lo, hi)`` for t in an open
    interval; the segment enters the rectangle where the two intervals overlap, through
    the face of the axis whose interval opens last.
    """
    t_in = np.zeros(pos.shape[:-1])
    t_out = np.ones(pos.shape[:-1])
    speed = np.full(pos.shape[:-1], np.inf)
    for axis, (lo, hi) in enumerate(((block[0], block[1]), (block[2], block[3]))):
        p, a = pos[..., axis], action[..., axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (lo - p) / a
            t1 = (hi - p) / a
        moving = a != 0
        inside = (p > lo) & (p < hi)
        near = np.where(moving, np.minimum(t0, t1), np.where(inside, -np.inf, np.inf))
        far = np.where(moving, np.maximum(t0, t1), np.where(inside, np.inf, -np.inf))
        speed = np.where(near > t_in, np.abs(a), speed)
        t_in = np.maximum(t_in, near)
        t_out = np.minimum(t_out, far)
    return np.where(t_in < t_out, t_in, np.inf), speed
