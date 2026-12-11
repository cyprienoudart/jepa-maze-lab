"""Collect an offline Two-Rooms dataset and draw its position coverage.

Writes ``$JEPA_MAZE_LAB_DATA/datasets/<name>/`` with ``trajectories.npz``, ``meta.json``
and ``coverage.png``, then prints the dataset statistics as JSON.

    uv run python scripts/collect.py                       # PLDM default: ~3M transitions, T=91
    uv run python scripts/collect.py --name random --good-fraction 0
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from jepa_maze_lab import data_dir  # noqa: E402
from jepa_maze_lab.data import CollectConfig, Trajectories, collect  # noqa: E402
from jepa_maze_lab.env import Layout  # noqa: E402


def parse_args() -> argparse.Namespace:
    d, lay = CollectConfig(), Layout()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="default", help="dataset folder under $JEPA_MAZE_LAB_DATA/datasets")
    p.add_argument("--transitions", type=int, default=d.n_transitions)
    p.add_argument("--length", type=int, default=d.length, help="positions per trajectory")
    p.add_argument("--good-fraction", type=float, default=d.good_fraction,
                   help="share of von Mises trajectories; the rest use a uniform random policy")
    p.add_argument("--kappa", type=float, default=d.kappa, help="von Mises concentration")
    p.add_argument("--confine", action="store_true", help="keep only trajectories that stay in one room")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--wall-x", type=int, default=lay.wall_x)
    p.add_argument("--door-y", type=int, default=lay.door_y)
    p.add_argument("--door-width", type=int, default=lay.door_width)
    return p.parse_args()


def coverage_figure(traj: Trajectories, path: Path) -> None:
    """Log-scaled 2D histogram of every visited position, walls overlaid."""
    lay = traj.layout
    xy = traj.positions.reshape(-1, 2)
    edges = np.arange(lay.size + 1) - 0.5
    hist, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=[edges, edges])
    stats = traj.stats()

    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(np.log1p(hist), cmap="viridis", origin="upper")
    walls = np.ma.masked_equal(lay.wall_image(), 0)
    ax.imshow(walls, cmap="gray_r", vmin=0, vmax=255, alpha=0.9, origin="upper")
    fig.colorbar(im, ax=ax, label="log(1 + visits)")
    ax.set_title(
        f"{stats['trajectories']} traj. x {stats['length']} steps, "
        f"{stats['crossed_fraction']:.0%} cross the door"
    )
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    tmp = path.with_name(f".{path.name}.tmp.png")
    fig.savefig(tmp, dpi=120)
    plt.close(fig)
    os.replace(tmp, path)


def main() -> None:
    a = parse_args()
    layout = Layout(wall_x=a.wall_x, door_y=a.door_y, door_width=a.door_width)
    config = CollectConfig(
        n_transitions=a.transitions, length=a.length, good_fraction=a.good_fraction,
        kappa=a.kappa, confine=a.confine, seed=a.seed, layout=layout,
    )
    out = data_dir() / "datasets" / a.name

    start = time.perf_counter()
    traj = collect(config)
    elapsed = time.perf_counter() - start
    traj.save(out)
    coverage_figure(traj, out / "coverage.png")

    print(json.dumps({**traj.stats(), "seconds": round(elapsed, 1), "path": str(out)}, indent=2))


if __name__ == "__main__":
    main()
