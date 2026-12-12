"""Trajectory stitching (PLDM, section 4.4): success rate against trajectory length, and on
a dataset where no trajectory changes rooms.

Every dataset holds the same number of transitions (3M by default); only the length of
its trajectories changes, or, for ``confined``, trajectories that leave their starting
room are drawn again. A PLDM world model (planned with latent MPPI) and the GCIQL baseline
are trained on each and measured on the planner's benchmark (:func:`jepa_maze_lab.plan.evaluate`,
100 pairs, half of them with the goal in the other room, reported separately).

Three steps, each one resumable (finished pieces are skipped):

    uv run python scripts/stitching.py collect          # datasets/stitching-<name>/
    uv run python scripts/stitching.py run --max-minutes 80
    uv run python scripts/stitching.py report           # eval/stitching/summary.json, figure.png

``run`` goes through the cells (dataset, seed) in the order of ``PLAN`` (or ``--cells``),
and for each one trains and evaluates PLDM, then GCIQL. It writes the models under
``runs/<prefix>-<dataset>-s<seed>/`` and ``baselines/<prefix>-<dataset>-gciql-s<seed>/``,
and one JSON per evaluation under ``eval/<prefix>/<dataset>-<method>-s<seed>.json``.
With ``--max-minutes`` it starts no new piece once that time has passed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from jepa_maze_lab import data_dir  # noqa: E402
from jepa_maze_lab.baselines import Agent, BaselineConfig  # noqa: E402
from jepa_maze_lab.baselines import train as train_baseline  # noqa: E402
from jepa_maze_lab.data import CollectConfig, Trajectories, collect  # noqa: E402
from jepa_maze_lab.plan import EvalConfig, MPPIConfig, MPPIPlanner, evaluate, write_json  # noqa: E402
from jepa_maze_lab.train import TrainConfig, load_run, resolve_device, save_run  # noqa: E402
from jepa_maze_lab.train import train as train_world_model  # noqa: E402

DATASETS: dict[str, CollectConfig] = {
    "T91": CollectConfig(length=91),
    "T65": CollectConfig(length=65),
    "T33": CollectConfig(length=33),
    "T17": CollectConfig(length=17),
    "confined": CollectConfig(length=91, confine=True),
}
"""Datasets of the study, by name. ``length`` counts positions, so T17 has 16 actions per
trajectory, the shortest that still holds one training sequence (H = 16)."""

LENGTHS = ("T91", "T65", "T33", "T17")
METHODS = ("pldm", "gciql")
PLAN = (
    ("confined", 0), ("T17", 0), ("T65", 0), ("T33", 0),
    ("confined", 1), ("confined", 2),
)
"""Cells (dataset, seed) in the order they run: one seed over the grid, then two more
seeds on the confined data. T91 is the default data, already measured on the corrected
generator (PLDM by the ablation, GCIQL by the baseline rerun, see :func:`baseline_records`),
so it is collected but not in the plan."""


def dataset_dir(prefix: str, name: str) -> Path:
    return data_dir() / "datasets" / f"{prefix}-{name}"


def eval_path(prefix: str, name: str, method: str, seed: int) -> Path:
    return data_dir() / "eval" / prefix / f"{name}-{method}-s{seed}.json"


def commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    return out.stdout.strip() or "unknown"


# Collect.


def collect_datasets(prefix: str, names: list[str], transitions: int | None = None) -> list[dict]:
    """Collect every missing dataset; returns their statistics."""
    out = []
    for name in names:
        directory = dataset_dir(prefix, name)
        if not (directory / "meta.json").exists():
            config = DATASETS[name] if transitions is None else replace(DATASETS[name], n_transitions=transitions)
            collect(config).save(directory)
        out.append({"dataset": name, **Trajectories.load(directory).stats()})
        print(json.dumps(out[-1]), flush=True)
    return out


# Run.


def run_cell(
    prefix: str, name: str, seed: int, method: str, device: str,
    eval_cfg: EvalConfig, pldm_steps: int, baseline_steps: int,
) -> dict:
    """Train (unless saved) and evaluate one method on one dataset; returns the record."""
    root = data_dir()
    dataset = f"{prefix}-{name}"
    data = Trajectories.load(root / "datasets" / dataset)
    start = time.perf_counter()
    if method == "pldm":
        run_dir = root / "runs" / f"{dataset}-s{seed}"
        if not (run_dir / "model.pt").exists():
            config = TrainConfig(dataset=dataset, steps=pldm_steps, seed=seed, device=device)
            save_run(train_world_model(config, data), run_dir)
        model, train_cfg, _ = load_run(run_dir, device=str(resolve_device(device)))
        mppi = MPPIConfig()
        policy = MPPIPlanner(model, mppi, device=resolve_device(device))
        info = {"path": str(run_dir), "train_config": train_cfg.to_dict(), "planner": mppi.to_dict()}
    else:
        run_dir = root / "baselines" / f"{dataset}-{method}-s{seed}"
        if not (run_dir / "agent.pt").exists():
            config = BaselineConfig(method=method, steps=baseline_steps, seed=seed)
            result = train_baseline(config, data, device=None if device == "auto" else device)
            result.agent.save(run_dir)
            write_json(run_dir / "history.json", {"history": result.history, "seconds": result.seconds})
        agent = Agent.load(run_dir, device=str(resolve_device(device)))
        policy = agent.act
        info = {"path": str(run_dir), "config": agent.config.to_dict()}
    res = {k: v for k, v in evaluate(policy, data.layout, eval_cfg).items() if k != "paths"}
    return {
        "dataset": name, "method": method, "seed": seed, "data": data.stats(),
        "collect_config": data.config.to_dict(), "model": info, "seconds": round(time.perf_counter() - start, 1),
        "commit": commit(), **res,
    }


def run(prefix: str, cells: list[tuple[str, int]], device: str, eval_cfg: EvalConfig,
        pldm_steps: int, baseline_steps: int, max_minutes: float | None) -> None:
    t0 = time.perf_counter()
    for name, seed in cells:
        for method in METHODS:
            path = eval_path(prefix, name, method, seed)
            if path.exists():
                continue
            if max_minutes is not None and time.perf_counter() - t0 > 60 * max_minutes:
                print(json.dumps({"stopped": "max-minutes reached", "next": [name, method, seed]}), flush=True)
                return
            record = run_cell(prefix, name, seed, method, device, eval_cfg, pldm_steps, baseline_steps)
            write_json(path, record)
            print(json.dumps({k: record[k] for k in (
                "dataset", "method", "seed", "success_rate", "success_rate_cross", "success_rate_same_room", "seconds",
            )}), flush=True)
    print(json.dumps({"done": True, "minutes": round((time.perf_counter() - t0) / 60, 1)}), flush=True)


# Report.


def summarize(records: list[dict]) -> list[dict]:
    """Mean and spread over seeds of each (dataset, method), in the order of DATASETS."""
    rows = []
    for name in DATASETS:
        for method in METHODS:
            rs = sorted((r for r in records if r["dataset"] == name and r["method"] == method), key=lambda r: r["seed"])
            if not rs:
                continue
            row = {"dataset": name, "method": method, "seeds": [r["seed"] for r in rs],
                   "crossed_fraction": rs[0]["data"]["crossed_fraction"], "length": rs[0]["data"]["length"]}
            for key in ("success_rate", "success_rate_cross", "success_rate_same_room"):
                v = np.array([r[key] for r in rs], dtype=float)
                row[key] = v.tolist()
                row[f"{key}_mean"] = float(v.mean())
                row[f"{key}_std"] = float(v.std())
            rows.append(row)
    return rows


def figure(rows: list[dict], path: Path) -> None:
    """Left: success against trajectory length; right: T91 against confined. Overall rate
    as solid lines / full bars, goals in the other room dashed / hatched."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [3, 2]})
    colours = {"pldm": "tab:blue", "gciql": "tab:orange"}
    for method in METHODS:
        pts = [r for r in rows if r["method"] == method and r["dataset"] in LENGTHS]
        pts.sort(key=lambda r: r["length"])
        if not pts:
            continue
        x = [r["length"] for r in pts]
        for key, style, label in (("success_rate", "-o", "all pairs"), ("success_rate_cross", "--s", "other room")):
            ax.errorbar(x, [r[f"{key}_mean"] for r in pts], yerr=[r[f"{key}_std"] for r in pts], fmt=style,
                        color=colours[method], capsize=3, label=f"{method.upper()}, {label}")
    ax.set_xlabel("trajectory length T (positions)")
    ax.set_ylabel("success rate")
    ax.set_xticks([17, 33, 65, 91])
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Same number of transitions, shorter trajectories", fontsize=10)

    names = [n for n in ("T91", "confined") if any(r["dataset"] == n for r in rows)]
    width = 0.2
    for i, method in enumerate(METHODS):
        for j, (key, hatch) in enumerate((("success_rate", None), ("success_rate_cross", "//"))):
            vals = [next((r for r in rows if r["dataset"] == n and r["method"] == method), None) for n in names]
            xs = np.arange(len(names)) + (2 * i + j - 1.5) * width
            bx.bar(xs, [v[f"{key}_mean"] if v else 0 for v in vals], width,
                   yerr=[v[f"{key}_std"] if v else 0 for v in vals], color=colours[method], hatch=hatch,
                   alpha=0.9 if j == 0 else 0.55, capsize=3, edgecolor="black", linewidth=0.5)
    bx.set_xticks(np.arange(len(names)), [f"{n}\n({next(r for r in rows if r['dataset'] == n)['crossed_fraction']:.0%} cross)"
                                          for n in names])
    bx.set_ylim(0, 1.02)
    bx.grid(alpha=0.3, axis="y")
    bx.set_title("No trajectory through the door (hatched: other room)", fontsize=10)
    bx.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colours[m]) for m in METHODS],
              labels=[m.upper() for m in METHODS], fontsize=8, loc="upper right")
    fig.tight_layout()
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    fig.savefig(tmp, dpi=130)
    plt.close(fig)
    os.replace(tmp, path)


def _check(path: Path, key: str, same: bool) -> None:
    if not same:
        raise ValueError(f"{path}: {key} differs from the default run on {DEFAULT_DATASET!r}, cannot stand for T91")


def _same_dict(saved: dict, want: dict) -> bool:
    return {k: v for k, v in saved.items() if k in want} == want


DEFAULT_DATASET = "default"


def baseline_records(name: str = "T91") -> list[dict]:
    """Results already measured on the corrected default data, as records of dataset ``name``:
    PLDM from the full-loss runs of the ablation (``eval/ablation/full-s<seed>.json``, 3
    seeds), GCIQL from the baseline rerun (``baselines/default-gciql-s<seed>/eval.json``).

    Every source is checked, so a later change cannot slip in unnoticed: the default
    dataset must have the config of ``DATASETS[name]`` (same trajectories, its transition
    count rounded differently), and each run the default training (read back through its
    own loader, which gives fields added after the run was saved their default value, as
    they were then), planner and benchmark. A source that differs raises ``ValueError``.
    """
    root = data_dir()
    meta_path = root / "datasets" / DEFAULT_DATASET / "meta.json"
    if not meta_path.exists():
        return []
    meta = json.loads(meta_path.read_text())
    cfg, want = CollectConfig.from_dict(meta["config"]), DATASETS[name]
    _check(meta_path, "collect config",
           cfg == replace(want, n_transitions=cfg.n_transitions) and cfg.n_trajectories == want.n_trajectories)
    stats = meta["stats"]
    out = []
    for path in sorted((root / "eval" / "ablation").glob("full-s*.json")):
        r = json.loads(path.read_text())
        _check(path, "train_config", TrainConfig.from_dict(r["train_config"]) == TrainConfig(dataset=DEFAULT_DATASET, seed=r["seed"]))
        _check(path, "planner", _same_dict(r["planner"], MPPIConfig().to_dict()))
        _check(path, "eval_config", _same_dict(r["eval_config"], EvalConfig().to_dict()))
        out.append({**r, "dataset": name, "method": "pldm", "data": stats})
    for path in sorted((root / "baselines").glob(f"{DEFAULT_DATASET}-gciql-s*/eval.json")):
        r = json.loads(path.read_text())
        _check(path, "config", r.get("dataset") == DEFAULT_DATASET
               and BaselineConfig(**r["config"]) == BaselineConfig(method="gciql", seed=r["seed"]))
        _check(path, "eval_config", _same_dict(r["eval_config"], EvalConfig().to_dict()))
        out.append({**r, "dataset": name, "method": "gciql", "data": stats})
    return out


def report(prefix: str) -> dict:
    out_dir = data_dir() / "eval" / prefix
    records = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*-s*.json"))]
    if not any(r["dataset"] == "T91" for r in records):
        records += baseline_records()
    rows = summarize(records)
    summary = {"rows": rows, "records": len(records), "commit": commit()}
    write_json(out_dir / "summary.json", summary)
    if rows:
        figure(rows, out_dir / "figure.png")
    return summary


def parse_cells(values: list[str] | None) -> list[tuple[str, int]]:
    if not values:
        return list(PLAN)
    cells = []
    for v in values:
        name, seed = v.split(":")
        if name not in DATASETS:
            raise SystemExit(f"unknown dataset {name!r}: one of {list(DATASETS)}")
        cells.append((name, int(seed)))
    return cells


def main() -> None:
    e = EvalConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("collect", "run", "report"))
    p.add_argument("--prefix", default="stitching", help="names the datasets, runs and eval folder")
    p.add_argument("--cells", nargs="+", help="dataset:seed pairs (default: PLAN)")
    p.add_argument("--transitions", type=int, default=None, help="override the 3M transitions (smoke tests)")
    p.add_argument("--device", default="auto")
    p.add_argument("--pldm-steps", type=int, default=TrainConfig.steps)
    p.add_argument("--baseline-steps", type=int, default=BaselineConfig.steps)
    p.add_argument("--pairs", type=int, default=e.n_pairs)
    p.add_argument("--budget", type=int, default=e.budget)
    p.add_argument("--max-minutes", type=float, default=None)
    a = p.parse_args()
    if a.command == "collect":
        collect_datasets(a.prefix, list(DATASETS), a.transitions)
    elif a.command == "run":
        eval_cfg = EvalConfig(n_pairs=a.pairs, budget=a.budget)
        run(a.prefix, parse_cells(a.cells), a.device, eval_cfg, a.pldm_steps, a.baseline_steps, a.max_minutes)
    else:
        print(json.dumps(report(a.prefix)["rows"], indent=2))


if __name__ == "__main__":
    main()
