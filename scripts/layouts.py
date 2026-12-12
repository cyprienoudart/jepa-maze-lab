"""Generalisation to unseen wall layouts (PLDM, Sobal et al. 2025, section 4.8), in small.

PLDM trains on 5 to 40 PointMaze layouts and is tested on held-out ones: planning with
the world model keeps working, model-free goal-conditioned RL does not. Here the layout
is the door of Two-Rooms: training layouts take their door from :data:`TRAIN_DOOR_Y` x
:data:`DOOR_WIDTHS`, test layouts put a door of the default width at heights of
:data:`TEST_DOOR_Y`, never used in training (at least 6 px from every training door
centre). Every observation carries the walls channel, so a model sees the layout.

For each seed and each N in {1, 3, 5, 10}, the seed draws N training layouts from the
pool (nested: the N = 3 layouts contain the N = 1 one), and one dataset of
``--transitions`` transitions is collected, split evenly between them (PLDM keeps the
total fixed as N grows). On it are trained a PLDM world model
(:func:`jepa_maze_lab.train.train`, planned with :class:`jepa_maze_lab.plan.MPPIPlanner`)
and a GCIQL agent (:func:`jepa_maze_lab.baselines.train`), then both are measured with
:func:`jepa_maze_lab.plan.evaluate` on crossing pairs only (the door matters only to
change room):

- ``unseen``: the test layouts, ``--unseen-pairs`` pairs on each;
- ``seen``: up to four training layouts, ``--seen-pairs`` pairs in all, spread evenly;
- ``swapped`` (with ``--swap``): the test layouts again, but the policy sees the walls
  of its first training layout instead of the true ones (the dynamics stay true). A
  policy that ignores the walls channel loses nothing; one that reads it is misled;
- ``prediction`` (PLDM only): the world model's prediction error over windows of
  ``horizon`` steps that pass the door, on fresh trajectories of the seen and the unseen
  layouts.

Outputs, under ``$JEPA_MAZE_LAB_DATA/layouts/<out>/``: ``models/<cell>/`` (the PLDM run
as :func:`save_run` writes it, or the GCIQL ``agent.pt``), ``cells/<cell>.json`` (one per
method, N and seed: configs, layouts, every measure, one record per pair), and
``summary.json`` with the figure ``layouts.png``. A cell's model and each of its measures
are reused when present, so a sweep can be split over several sessions;
``--max-minutes`` stops before starting a cell once the time is spent.

    uv run python scripts/layouts.py --seed 0 --max-minutes 85
    uv run python scripts/layouts.py --seed 1 --seed 2 --n 1 --n 10
    uv run python scripts/layouts.py --seed 0 --swap          # add the wall-swap test
    uv run python scripts/layouts.py --summary-only
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from jepa_maze_lab import data_dir  # noqa: E402
from jepa_maze_lab.baselines import Agent, BaselineConfig  # noqa: E402
from jepa_maze_lab.baselines import train as train_baseline  # noqa: E402
from jepa_maze_lab.data import CollectConfig, Trajectories, collect, concat  # noqa: E402
from jepa_maze_lab.env import Layout  # noqa: E402
from jepa_maze_lab.plan import (  # noqa: E402
    EvalConfig,
    MPPIConfig,
    MPPIPlanner,
    Policy,
    evaluate,
    wilson_interval,
    write_json,
)
from jepa_maze_lab.train import MODEL, TrainConfig, load_run, resolve_device, save_run  # noqa: E402
from jepa_maze_lab.train import train as train_world_model  # noqa: E402

TRAIN_DOOR_Y = (10, 22, 34, 46)
DOOR_WIDTHS = (7, 9, 11)
TEST_DOOR_Y = (16, 28, 40, 52)
TEST_DOOR_WIDTH = 9
NS = (1, 3, 5, 10)
METHODS = ("pldm", "gciql")
SEEN_LAYOUTS = 4
"""Most training layouts the ``seen`` measure visits."""


def train_pool() -> list[Layout]:
    """Every layout a training set may draw: 4 door heights x 3 door widths."""
    return [Layout(door_y=y, door_width=w) for y in TRAIN_DOOR_Y for w in DOOR_WIDTHS]


def test_layouts() -> list[Layout]:
    """The held-out layouts: a door of the default width at heights never trained on."""
    return [Layout(door_y=y, door_width=TEST_DOOR_WIDTH) for y in TEST_DOOR_Y]


def training_indices(n: int, seed: int) -> list[int]:
    """Indices in :func:`train_pool` of the ``n`` training layouts of ``seed``; nested in ``n``."""
    pool = len(train_pool())
    if not 1 <= n <= pool:
        raise ValueError(f"n must be in [1, {pool}]")
    return [int(i) for i in np.random.default_rng(seed).permutation(pool)[:n]]


def dataset(n: int, seed: int, transitions: int, length: int = CollectConfig.length) -> Trajectories:
    """``transitions`` transitions split evenly over the ``n`` training layouts of ``seed``.

    The part of layout ``i`` of the pool is collected with seed ``1000 * seed + i``, so
    a layout's trajectories are the same whatever N, up to their number.
    """
    pool = train_pool()
    parts = [
        collect(CollectConfig(n_transitions=transitions // n, length=length, seed=1000 * seed + i, layout=pool[i]))
        for i in training_indices(n, seed)
    ]
    return concat(parts)


class WallSwap:
    """Wraps a policy so that it sees ``walls`` instead of the true walls channel, in both
    the observation and the goal; the episode itself runs on the true layout."""

    def __init__(self, policy: Policy, walls: np.ndarray):
        self.policy = policy
        self.walls = walls

    def __call__(self, obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
        obs, goal = obs.copy(), goal.copy()
        obs[:, 1] = self.walls
        goal[:, 1] = self.walls
        return self.policy(obs, goal)

    def reset(self, n: int) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset(n)

    def keep(self, mask: np.ndarray) -> None:
        if hasattr(self.policy, "keep"):
            self.policy.keep(mask)


def spread(total: int, k: int) -> list[int]:
    """``total`` pairs over at most ``k`` layouts, as evenly as possible, none empty."""
    k = min(k, total)
    q, r = divmod(total, k)
    return [q + (i < r) for i in range(k)]


def measure(policy: Policy, layouts: list[Layout], pairs: list[int], base: EvalConfig) -> dict:
    """Success over crossing pairs on several layouts: ``pairs[k]`` pairs on ``layouts[k]``,
    drawn with seed ``base.seed + k``. Pooled rate with its Wilson interval, rate per layout."""
    per_layout = []
    for k, (layout, n) in enumerate(zip(layouts, pairs, strict=True)):
        cfg = replace(base, n_pairs=n, cross_fraction=1.0, seed=base.seed + k)
        res = {key: v for key, v in evaluate(policy, layout, cfg).items() if key != "paths"}
        per_layout.append({"layout": layout.to_dict(), **res})
    k = sum(r["successes"] for r in per_layout)
    n = sum(r["n_pairs"] for r in per_layout)
    return {
        "success_rate": k / n,
        "ci95": list(wilson_interval(k, n)),
        "successes": k,
        "n_pairs": n,
        "mean_final_distance": float(np.mean([p["final_distance"] for r in per_layout for p in r["pairs"]])),
        "per_layout": per_layout,
    }


@torch.no_grad()
def door_prediction_error(
    model, layouts: list[Layout], horizon: int, seed: int, trajectories: int = 2000, windows: int = 256
) -> dict:
    """Mean squared prediction error of ``model`` over ``horizon`` steps, on windows of
    fresh trajectories that enter the doorway mid-window, per layout and pooled.

    The error is divided by the mean squared distance between the target embeddings and
    their mean, so it reads as a share of the embedding variance.
    """
    device = next(model.parameters()).device
    rows = []
    for k, layout in enumerate(layouts):
        cfg = CollectConfig(n_transitions=(CollectConfig.length - 1) * trajectories, seed=10_000 + seed * 100 + k)
        data = collect(replace(cfg, layout=layout))
        rooms = layout.room(data.positions)
        first_door = np.argmax(rooms == 0, axis=1)
        start = first_door - horizon // 2
        ok = (rooms == 0).any(axis=1) & (start >= 0) & (start + horizon < data.positions.shape[1])
        idx = np.flatnonzero(ok)[:windows]
        steps = start[idx, None] + np.arange(horizon + 1)
        obs = layout.render(data.positions[idx[:, None], steps])
        act = data.actions[idx[:, None], steps[:, :-1]]
        z, pred = model(torch.from_numpy(obs).to(device), torch.from_numpy(act).to(device))
        target = z[:, 1:]
        err = (pred - target).pow(2).mean().item()
        spread = (target - target.mean(dim=(0, 1))).pow(2).mean().item()
        rows.append({"layout": layout.to_dict(), "windows": len(idx), "mse": err, "relative_mse": err / spread})
    return {
        "relative_mse": float(np.mean([r["relative_mse"] for r in rows])),
        "mse": float(np.mean([r["mse"] for r in rows])),
        "per_layout": rows,
    }


@dataclass(frozen=True)
class Settings:
    transitions: int = 3_000_000
    pldm_steps: int = TrainConfig.steps
    baseline_steps: int = BaselineConfig.steps
    unseen_pairs: int = 25
    """Crossing pairs per test layout."""
    seen_pairs: int = 50
    """Crossing pairs over the visited training layouts, split evenly."""
    prediction_trajectories: int = 2000
    """Fresh trajectories collected per layout for the prediction-error measure."""
    eval: EvalConfig = EvalConfig()
    mppi: MPPIConfig = MPPIConfig()


def cell_name(method: str, n: int, seed: int) -> str:
    return f"{method}-n{n}-s{seed}"


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    return out.stdout.strip() or "unknown"


def run_cell(method: str, n: int, seed: int, s: Settings, root: Path, device: torch.device, swap: bool) -> dict:
    """Train (or reload) one cell's model, then fill every missing measure of its JSON."""
    name = cell_name(method, n, seed)
    model_dir, path = root / "models" / name, root / "cells" / f"{name}.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    pool = train_pool()
    train_layouts = [pool[i] for i in training_indices(n, seed)]
    seen_pairs = spread(s.seen_pairs, min(len(train_layouts), SEEN_LAYOUTS))
    seen = train_layouts[: len(seen_pairs)]
    unseen = test_layouts()
    record |= {
        "method": method,
        "n_layouts": n,
        "seed": seed,
        "train_layouts": [layout.to_dict() for layout in train_layouts],
        "test_layouts": [layout.to_dict() for layout in unseen],
        "transitions": s.transitions,
        "eval_config": s.eval.to_dict(),
    }

    if method == "pldm":
        if not (model_dir / MODEL).exists():
            traj = dataset(n, seed, s.transitions)
            config = TrainConfig(dataset=f"layouts-{name}", steps=s.pldm_steps, seed=seed, device=str(device))
            result = train_world_model(config, traj, progress=lambda e: print(f"[{name}]", json.dumps(e), flush=True))
            save_run(result, model_dir)
            record["train_metrics"] = result.metrics
            record["commit_train"] = git_commit()
            del traj, result
        model, config, metrics = load_run(model_dir, device=str(device))
        record["train_config"] = config.to_dict()
        record["train_metrics"] = metrics
        record["planner"] = {"type": "mppi", **s.mppi.to_dict(), "cost": "goal_distance"}

        def make_policy() -> Policy:
            return MPPIPlanner(model, s.mppi, device=device)

        if "prediction" not in record:
            record["prediction"] = {
                key: door_prediction_error(model, lays, config.horizon, seed, s.prediction_trajectories)
                for key, lays in (("seen", seen), ("unseen", unseen))
            }
    else:
        if not (model_dir / "agent.pt").exists():
            traj = dataset(n, seed, s.transitions)
            config = BaselineConfig(method=method, steps=s.baseline_steps, seed=seed)
            result = train_baseline(config, traj, device=device, log=lambda r: print(f"[{name}]", _fmt(r), flush=True))
            result.agent.save(model_dir)
            write_json(model_dir / "history.json", {"history": result.history, "seconds": result.seconds})
            record["train_seconds"] = result.seconds
            record["commit_train"] = git_commit()
            del traj, result
        agent = Agent.load(model_dir, device=device)
        record["train_config"] = agent.config.to_dict()

        def make_policy() -> Policy:
            return agent.act

    todo = {"unseen": (unseen, [s.unseen_pairs] * len(unseen), None), "seen": (seen, seen_pairs, None)}
    if swap:
        todo["swapped"] = (unseen, [s.unseen_pairs] * len(unseen), train_layouts[0].wall_image())
    for key, (layouts, pairs, walls) in todo.items():
        if key in record:
            continue
        start = time.perf_counter()
        policy = make_policy() if walls is None else WallSwap(make_policy(), walls)
        record[key] = measure(policy, layouts, pairs, s.eval) | {"seconds": round(time.perf_counter() - start, 1)}
        record[f"commit_{key}"] = git_commit()
        write_json(path, record)  # each measure is kept as soon as it is taken
        print(f"[{name}] {key}: {record[key]['success_rate']:.3f} in {record[key]['seconds']} s", flush=True)
    write_json(path, record)
    return record


def summarise(root: Path) -> dict:
    """Mean and per-seed rates for every (method, N) found under ``cells/``."""
    cells = [json.loads(p.read_text()) for p in sorted((root / "cells").glob("*.json"))]
    table = {}
    for c in cells:
        row = table.setdefault(c["method"], {}).setdefault(str(c["n_layouts"]), {"seeds": []})
        row["seeds"].append(c["seed"])
        for key in ("unseen", "seen", "swapped"):
            if key in c:
                row.setdefault(key, []).append(c[key]["success_rate"])
        if "swapped" in c:
            # The true-walls rate of the same seeds, so the swap is compared seed for seed.
            row.setdefault("unseen_swap_seeds", []).append(c["unseen"]["success_rate"])
        if "prediction" in c:
            for key in ("seen", "unseen"):
                row.setdefault(f"prediction_{key}", []).append(c["prediction"][key]["relative_mse"])
    for rows in table.values():
        for row in rows.values():
            for key in list(row):
                if key != "seeds":
                    row[f"{key}_mean"] = float(np.mean(row[key]))
                    row[f"{key}_std"] = float(np.std(row[key]))
    return {"table": table, "cells": len(cells), "test_door_y": TEST_DOOR_Y, "train_door_y": TRAIN_DOOR_Y}


def draw(summary: dict, path: Path) -> None:
    """Success against N, seen (dashed) and unseen (solid), and the wall-swap test."""
    colours = {"pldm": "tab:blue", "gciql": "tab:orange"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for method, rows in summary["table"].items():
        ns = sorted(rows, key=int)
        for key, style in (("unseen", "-o"), ("seen", "--s")):
            have = [n for n in ns if key in rows[n]]
            if not have:
                continue
            x = [int(n) for n in have]
            mean = [rows[n][f"{key}_mean"] for n in have]
            std = [rows[n][f"{key}_std"] for n in have]
            ax.errorbar(x, mean, yerr=std, fmt=style, color=colours.get(method), capsize=3, label=f"{method}, {key}")
            for n in have:
                ax.plot([int(n)] * len(rows[n][key]), rows[n][key], ".", color=colours.get(method), alpha=0.4)
    ax.set_xscale("log")
    ax.set_xticks(NS, [str(n) for n in NS])
    ax.set_xlabel("training layouts N")
    ax.set_ylabel("success rate, crossing pairs")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Seen and unseen door layouts (mean and std over seeds)", fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[1]
    bars = [
        (f"{m}\nN={n}\n{len(rows[n]['swapped'])} seed(s)", rows[n]["unseen_swap_seeds_mean"], rows[n]["swapped_mean"],
         colours.get(m))
        for m, rows in summary["table"].items()
        for n in sorted(rows, key=int)
        if "swapped" in rows[n]
    ]
    x = np.arange(len(bars))
    ax.bar(x - 0.2, [b[1] for b in bars], 0.4, color=[b[3] for b in bars], label="true walls")
    ax.bar(x + 0.2, [b[2] for b in bars], 0.4, color=[b[3] for b in bars], alpha=0.4, hatch="//", label="walls swapped")
    ax.set_xticks(x, [b[0] for b in bars], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title("Unseen layouts: true walls channel vs a training layout's", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    fig.savefig(tmp, dpi=130)
    plt.close(fig)
    tmp.replace(path)


def _fmt(row: dict) -> str:
    return ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items())


def parse_args() -> argparse.Namespace:
    s = Settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, action="append", default=[], help="repeatable (default: 0)")
    p.add_argument("--n", type=int, action="append", default=[], help=f"repeatable (default: {NS})")
    p.add_argument("--method", choices=METHODS, action="append", default=[], help="repeatable (default: both)")
    p.add_argument("--swap", action="store_true", help="also run the wall-swap test")
    p.add_argument("--out", default="default", help="folder under $JEPA_MAZE_LAB_DATA/layouts")
    p.add_argument("--max-minutes", type=float, default=None, help="start no cell after this many minutes")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--transitions", type=int, default=s.transitions)
    p.add_argument("--pldm-steps", type=int, default=s.pldm_steps)
    p.add_argument("--baseline-steps", type=int, default=s.baseline_steps)
    p.add_argument("--unseen-pairs", type=int, default=s.unseen_pairs)
    p.add_argument("--seen-pairs", type=int, default=s.seen_pairs)
    p.add_argument("--budget", type=int, default=s.eval.budget)
    p.add_argument("--samples", type=int, default=s.mppi.samples)
    p.add_argument("--horizon", type=int, default=s.mppi.horizon)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    root = data_dir() / "layouts" / a.out
    settings = Settings(
        transitions=a.transitions, pldm_steps=a.pldm_steps, baseline_steps=a.baseline_steps,
        unseen_pairs=a.unseen_pairs, seen_pairs=a.seen_pairs, eval=replace(Settings.eval, budget=a.budget),
        mppi=replace(Settings.mppi, samples=a.samples, horizon=a.horizon),
    )
    if not a.summary_only:
        device = resolve_device(a.device)
        start = time.perf_counter()
        cells = [(m, n, seed) for seed in a.seed or [0] for n in a.n or NS for m in a.method or METHODS]
        for method, n, seed in cells:
            if a.max_minutes is not None and (time.perf_counter() - start) / 60 > a.max_minutes:
                print(f"stopping: {a.max_minutes} min spent, rerun the same command to resume", flush=True)
                break
            run_cell(method, n, seed, settings, root, device, a.swap)
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
    summary = summarise(root)
    summary["commit"] = git_commit()
    write_json(root / "summary.json", summary)
    if summary["cells"]:
        draw(summary, root / "layouts.png")
    print(json.dumps(summary["table"], indent=2))


if __name__ == "__main__":
    main()
