"""Measure the goal-reaching success rate of latent MPPI planners and of a random policy.

For every ``--run`` (a world model saved under ``$JEPA_MAZE_LAB_DATA/runs/<run>/``) and,
with ``--random``, for the random policy, runs the benchmark of
:mod:`jepa_maze_lab.plan` and writes ``$JEPA_MAZE_LAB_DATA/eval/<out>/<variant>.json``
(model, success rate, 95 % interval, configs, one record per pair). With ``--figure``,
also draws the planned trajectories of a few pairs per variant into
``$JEPA_MAZE_LAB_DATA/eval/<out>/trajectories.png``. Prints a summary as JSON.

    uv run python scripts/evaluate.py --run pldm --run collapsed --random --figure
    uv run python scripts/evaluate.py --run pldm --pairs 10 --budget 50 --out smoke
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from jepa_maze_lab import data_dir  # noqa: E402
from jepa_maze_lab.data import read_configs  # noqa: E402
from jepa_maze_lab.env import Layout  # noqa: E402
from jepa_maze_lab.plan import EvalConfig, MPPIConfig, MPPIPlanner, RandomPolicy, evaluate, write_json  # noqa: E402
from jepa_maze_lab.train import load_run, resolve_device  # noqa: E402


def parse_args() -> argparse.Namespace:
    e, m = EvalConfig(), MPPIConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", default=[], help="world model under $JEPA_MAZE_LAB_DATA/runs (repeatable)")
    p.add_argument("--random", action="store_true", help="also evaluate the random policy")
    p.add_argument("--out", default="plan", help="output folder under $JEPA_MAZE_LAB_DATA/eval")
    p.add_argument("--figure", action="store_true", help="draw planned trajectories")
    p.add_argument("--device", default="auto")
    p.add_argument("--pairs", type=int, default=e.n_pairs)
    p.add_argument("--cross-fraction", type=float, default=e.cross_fraction)
    p.add_argument("--budget", type=int, default=e.budget)
    p.add_argument("--radius", type=float, default=e.success_radius)
    p.add_argument("--pair-seed", type=int, default=e.seed)
    p.add_argument("--horizon", type=int, default=m.horizon)
    p.add_argument("--samples", type=int, default=m.samples)
    p.add_argument("--iterations", type=int, default=m.iterations)
    p.add_argument("--noise-std", type=float, default=m.noise_std)
    p.add_argument("--temperature", type=float, default=m.temperature)
    p.add_argument("--seed", type=int, default=m.seed, help="planner and random-policy seed")
    a = p.parse_args()
    if not a.run and not a.random:
        p.error("give at least one --run or --random")
    return a


def commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    return out.stdout.strip() or "unknown"


def draw(results: dict[str, dict], layout: Layout, path: Path, per_kind: int = 3) -> None:
    """One panel per variant: the first ``per_kind`` crossing and same-room pairs."""
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 4.4), squeeze=False)
    for ax, (name, res) in zip(axes[0], results.items()):
        cross = np.array([p["cross"] for p in res["pairs"]])
        shown = np.concatenate([np.flatnonzero(cross)[:per_kind], np.flatnonzero(~cross)[:per_kind]])
        ax.imshow(layout.wall_image(), cmap="Greys", origin="upper", vmin=0, vmax=400)
        for j, i in enumerate(shown):
            pair, xy = res["pairs"][i], res["paths"][i]
            colour = plt.cm.tab10(j % 10)
            end = pair["steps"] if pair["success"] else len(xy) - 1
            ax.plot(xy[: end + 1, 0], xy[: end + 1, 1], "-", lw=1.2, color=colour)
            ax.plot(*pair["start"], "o", ms=5, color=colour)
            ax.plot(*pair["goal"], "*", ms=11, color=colour, mec="black", mew=0.5)
        ax.set_title(f"{name}: {res['success_rate']:.0%} success", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Planned trajectories (dot: start, star: goal)", fontsize=10)
    fig.tight_layout()
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    fig.savefig(tmp, dpi=130)
    plt.close(fig)
    tmp.replace(path)


def main() -> None:
    a = parse_args()
    device = resolve_device(a.device)
    eval_cfg = EvalConfig(
        n_pairs=a.pairs, cross_fraction=a.cross_fraction, budget=a.budget, success_radius=a.radius, seed=a.pair_seed
    )
    mppi_cfg = MPPIConfig(
        horizon=a.horizon, samples=a.samples, iterations=a.iterations, noise_std=a.noise_std,
        temperature=a.temperature, seed=a.seed,
    )
    out_dir = data_dir() / "eval" / a.out
    models = {run: load_run(data_dir() / "runs" / run, device=str(device)) for run in a.run}
    layouts = {dataset_layout(cfg.dataset) for _, cfg, _ in models.values()}
    if len(layouts) > 1:
        raise SystemExit("the runs were trained on different layouts: evaluate them separately")
    layout = layouts.pop() if layouts else Layout()
    variants = [(run, "mppi") for run in a.run] + ([("random", "random")] if a.random else [])
    results: dict[str, dict] = {}
    summary = []
    for name, kind in variants:
        start = time.perf_counter()
        if kind == "mppi":
            model, train_cfg, _ = models[name]
            policy = MPPIPlanner(model, mppi_cfg, device=device)
            planner = {"type": "mppi", **mppi_cfg.to_dict(), "cost": "goal_distance"}
            model_info = {"run": name, "path": str(data_dir() / "runs" / name), "train_config": train_cfg.to_dict()}
        else:
            policy = RandomPolicy(a.seed)
            planner = {"type": "random", "seed": a.seed}
            model_info = None
        res = evaluate(policy, layout, eval_cfg)
        res["seconds"] = round(time.perf_counter() - start, 1)
        results[name] = res
        record = {
            "variant": name, "model": model_info, "planner": planner, "layout": layout.to_dict(),
            "device": str(device), "commit": commit(), **{k: v for k, v in res.items() if k != "paths"},
        }
        write_json(out_dir / f"{name}.json", record)
        line = {k: res[k] for k in ("success_rate", "ci95", "success_rate_cross", "success_rate_same_room",
                                    "mean_final_distance", "seconds")}
        summary.append({"variant": name, **line})
        print(json.dumps(summary[-1]), flush=True)
    if a.figure:
        draw(results, layout, out_dir / "trajectories.png")
    print(json.dumps({"out": str(out_dir), "results": summary}, indent=2))


def dataset_layout(dataset: str) -> Layout:
    """The layout of a single-layout dataset under ``$JEPA_MAZE_LAB_DATA/datasets``."""
    configs = read_configs(data_dir() / "datasets" / dataset)
    if len(configs) != 1:
        raise SystemExit(f"dataset {dataset} mixes {len(configs)} layouts: evaluate it with scripts/layouts.py")
    return configs[0].layout


if __name__ == "__main__":
    main()
