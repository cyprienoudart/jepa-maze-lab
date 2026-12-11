"""Data quality and data quantity sweep of PLDM against offline goal-conditioned RL
(Sobal et al. 2025, section 4.3 and figure 4, left and right), on Two-Rooms.

Two axes, each a family of datasets made by :func:`jepa_maze_lab.data.collect`:

- **quality**: 3M transitions, a fraction ``good_fraction`` of good (von Mises)
  trajectories, the rest drawn by the uniform random policy (figure 4 left: 0 to 0.16);
- **size**: good trajectories only, fewer and fewer transitions (figure 4 right).

Both curves share the anchor: the default dataset (good fraction 1, 3M transitions).

For every cell (point, method, seed) the method is trained on the point's dataset and
measured on the benchmark of :mod:`jepa_maze_lab.plan` (default :class:`EvalConfig`):
``pldm`` is the world model of :mod:`jepa_maze_lab.train` planned by latent MPPI (default
:class:`MPPIConfig`, H=64), ``gciql`` and ``gcbc`` are the baselines of
:mod:`jepa_maze_lab.baselines` with their default config. Seed ``s`` sets both the
training seed and the dataset seed of a cell; the anchor keeps the default dataset (seed
0), whose 3M transitions make the draw irrelevant.

Anchor cells reuse what earlier tasks already measured, with the same configs: PLDM from
the loss ablation's full objective (``eval/ablation/full-s<seed>.json``), the baselines
from ``baselines/default-<method>-s<seed>/eval.json``. A missing one is trained here.

Outputs, all under ``$JEPA_MAZE_LAB_DATA``:

- ``datasets/sweep/<point>-s<seed>/``: the dataset of a cell;
- ``runs/sweep/<point>-s<seed>/`` (PLDM, :func:`save_run`) and
  ``baselines/sweep/<point>-<method>-s<seed>/`` (``agent.pt``, ``history.json``);
- ``eval/sweep/<point>-<method>-s<seed>.json``: success rate and one record per pair;
- ``eval/sweep/summary.json`` and ``eval/sweep/data_sweep.png``: means over seeds.

The cells run in a fixed order: seed 0 over the whole grid (PLDM, GCIQL), then the other
seeds on the key points (and the anchor), then GCBC. Finished cells are reused, and
``--minutes`` stops before a cell that would not fit, so the sweep runs over several
compute slots and resumes where it stopped.

    uv run python scripts/data_sweep.py --list                 # the plan, done / to do
    uv run python scripts/data_sweep.py --minutes 85           # one compute slot
    uv run python scripts/data_sweep.py --summary-only         # table and figure only
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from jepa_maze_lab import data_dir  # noqa: E402
from jepa_maze_lab.baselines import Agent, BaselineConfig  # noqa: E402
from jepa_maze_lab.baselines import train as train_baseline  # noqa: E402
from jepa_maze_lab.data import META, CollectConfig, Trajectories, collect  # noqa: E402
from jepa_maze_lab.plan import EvalConfig, MPPIConfig, MPPIPlanner, evaluate, wilson_interval, write_json  # noqa: E402
from jepa_maze_lab.train import MODEL, TrainConfig, load_run, resolve_device, save_run  # noqa: E402
from jepa_maze_lab.train import train as train_world_model  # noqa: E402

OUT = "sweep"
METHODS = ("pldm", "gciql", "gcbc")
DEFAULT_TRANSITIONS = CollectConfig().n_transitions


@dataclass(frozen=True)
class Point:
    """One dataset of the sweep: ``axis`` is ``quality``, ``size`` or ``anchor``."""

    axis: str
    value: float

    @property
    def name(self) -> str:
        if self.axis == "anchor":
            return "default"
        return f"quality-{self.value:g}" if self.axis == "quality" else f"size-{int(self.value)}"

    def collect_config(self, seed: int) -> CollectConfig:
        if self.axis == "quality":
            return CollectConfig(good_fraction=self.value, seed=seed)
        if self.axis == "size":
            return CollectConfig(n_transitions=int(self.value), seed=seed)
        return CollectConfig()

    def dataset(self, seed: int) -> str:
        """Dataset folder under ``datasets/``."""
        return "default" if self.axis == "anchor" else f"{OUT}/{self.name}-s{seed}"

    def x(self, axis: str) -> float:
        """Abscissa on the curve of ``axis`` (the anchor lies on both)."""
        if self.axis == "anchor":
            return 1.0 if axis == "quality" else float(DEFAULT_TRANSITIONS)
        return self.value


ANCHOR = Point("anchor", 1.0)
QUALITY = tuple(Point("quality", q) for q in (0.02, 0.0))
"""Good fractions at 3M transitions. Figure 4 left spans 0 to 0.16 and its curves move
below 0.02 (flat above); 1.0 is the anchor."""
SIZE = tuple(Point("size", n) for n in (30_000, 5_000, 1_000))
"""Transitions with good data only: figure 4 right is flat above ~20k and falls between
~6k and ~600 ("almost 80 %" at a few thousand)."""
KEY = (QUALITY[-1], SIZE[1])
"""Points measured with every seed: random data only, and a few thousand transitions,
the two claims of the paper."""
SEEDS = (0, 1, 2)

ESTIMATE_MINUTES = {"pldm": 15.0, "gciql": 14.0, "gcbc": 4.0}
"""Wall time of one cell on the shared Mac (training + evaluation), from 3.3, 3.4 and 3.10
under load; ``--minutes`` uses it to stop before a cell that would not fit."""


@dataclass(frozen=True)
class Cell:
    point: Point
    method: str
    seed: int

    @property
    def name(self) -> str:
        return f"{self.point.name}-{self.method}-s{self.seed}"


def plan(methods: tuple[str, ...] = METHODS, seeds: tuple[int, ...] = SEEDS) -> list[Cell]:
    """Every cell, in run order: seed 0 on the whole grid, then the other seeds on the
    anchor and the key points; PLDM and GCIQL first, GCBC last (if the budget allows)."""
    first, rest = seeds[:1], seeds[1:]
    grid = (ANCHOR, *QUALITY, *SIZE)
    order: list[Cell] = []
    for group in (tuple(m for m in methods if m != "gcbc"), tuple(m for m in methods if m == "gcbc")):
        order += [Cell(p, m, s) for s in first for p in grid for m in group]
        order += [Cell(p, m, s) for s in rest for p in (ANCHOR, *KEY) for m in group]
    return order


@dataclass
class Settings:
    """How a cell is trained and measured; tests shrink it."""

    root: Path
    device: str = "auto"
    world_model: TrainConfig = field(default_factory=TrainConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    mppi: MPPIConfig = field(default_factory=MPPIConfig)

    def eval_path(self, cell: Cell) -> Path:
        return self.root / "eval" / OUT / f"{cell.name}.json"

    def model_dir(self, cell: Cell) -> Path:
        if cell.method == "pldm":
            return self.root / "runs" / OUT / f"{cell.point.name}-s{cell.seed}"
        return self.root / "baselines" / OUT / cell.name

    def anchor_source(self, cell: Cell) -> Path:
        """Where an earlier task measured the anchor cell."""
        if cell.method == "pldm":
            return self.root / "eval" / "ablation" / f"full-s{cell.seed}.json"
        return self.root / "baselines" / f"default-{cell.method}-s{cell.seed}" / "eval.json"


def commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    return out.stdout.strip() or "unknown"


def free_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def anchor_reusable(cell: Cell, s: Settings) -> bool:
    """An anchor cell measured by an earlier task counts only if it was measured after the
    default dataset was last collected: a result older than its data was measured on
    other data (for instance before a fix of the generator), and is trained again here."""
    if cell.point != ANCHOR or not s.anchor_source(cell).exists():
        return False
    meta = s.root / "datasets" / ANCHOR.dataset(cell.seed) / META
    return not meta.exists() or s.anchor_source(cell).stat().st_mtime >= meta.stat().st_mtime


def is_done(cell: Cell, s: Settings) -> bool:
    return s.eval_path(cell).exists() or anchor_reusable(cell, s)


def dataset(cell: Cell, s: Settings) -> Trajectories:
    """Load the cell's dataset, collecting it first if it does not exist. A dataset on
    disk made by another config (for instance by the generator before PLDM's door
    trajectories) is refused rather than trained on."""
    folder = s.root / "datasets" / cell.point.dataset(cell.seed)
    expected = cell.point.collect_config(cell.seed)
    if not (folder / META).exists():
        collect(expected).save(folder)
    traj = Trajectories.load(folder)
    if traj.config != expected:
        raise ValueError(f"{folder} was collected with {traj.config}, the sweep expects {expected}")
    return traj


SUMMARY_KEYS = ("successes", "n_pairs", "success_rate", "ci95", "success_rate_cross", "success_rate_same_room",
                "mean_final_distance")


def anchor_record(cell: Cell, s: Settings) -> dict:
    """The anchor cell as an earlier task measured it, in this sweep's record format."""
    path = s.anchor_source(cell)
    rec = json.loads(path.read_text())
    return {
        "point": ANCHOR.name, "axis": ANCHOR.axis, "value": ANCHOR.value, "method": cell.method,
        "seed": cell.seed, "dataset": "default", "source": str(path),
        **{k: rec[k] for k in SUMMARY_KEYS},
    }


def load_record(cell: Cell, s: Settings) -> dict | None:
    """The record of a finished cell (this sweep's, or the anchor's earlier one), else None."""
    if s.eval_path(cell).exists():
        return json.loads(s.eval_path(cell).read_text())
    if anchor_reusable(cell, s):
        return anchor_record(cell, s)
    return None


def run_cell(cell: Cell, s: Settings) -> dict:
    """Train (or reload) and evaluate one cell; return its record, written to ``eval/sweep``."""
    done = load_record(cell, s)
    if done is not None:
        return done
    traj = dataset(cell, s)
    device = resolve_device(s.device)
    folder = s.model_dir(cell)
    start = time.perf_counter()
    train_info: dict = {}
    if cell.method == "pldm":
        if (folder / MODEL).exists():
            model, config, metrics = load_run(folder, device=str(device))
        else:
            config = replace(s.world_model, dataset=cell.point.dataset(cell.seed), seed=cell.seed, device=s.device)
            result = train_world_model(config, traj, progress=lambda e: print(json.dumps({"cell": cell.name, **e}),
                                                                               flush=True))
            save_run(result, folder)
            model, metrics = result.model.to(device).eval(), result.metrics
            del result
        train_info = {"train_config": config.to_dict(), "train_metrics": metrics}
        policy = MPPIPlanner(model, s.mppi, device=device)
        planner = {"type": "mppi", **s.mppi.to_dict(), "cost": "goal_distance"}
    else:
        if (folder / "agent.pt").exists():
            agent = Agent.load(folder, device=device)
        else:
            config = replace(s.baseline, method=cell.method, seed=cell.seed)
            result = train_baseline(config, traj, device=device,
                                    log=lambda r: print(json.dumps({"cell": cell.name, **r}), flush=True))
            agent = result.agent
            agent.save(folder)
            write_json(folder / "history.json", {"history": result.history})
        train_info = {"train_config": agent.config.to_dict()}
        policy = agent.act
        planner = {"type": cell.method}
    train_seconds = round(time.perf_counter() - start, 1)
    start = time.perf_counter()
    res = evaluate(policy, traj.layout, s.eval)
    res.pop("paths")
    record = {
        "point": cell.point.name, "axis": cell.point.axis, "value": cell.point.value, "method": cell.method,
        "seed": cell.seed, "dataset": cell.point.dataset(cell.seed), "dataset_stats": traj.stats(),
        "model": str(folder), **train_info, "planner": planner, "device": str(device), "commit": commit(),
        "train_seconds": train_seconds, "eval_seconds": round(time.perf_counter() - start, 1), **res,
    }
    write_json(s.eval_path(cell), record)
    del policy
    free_memory()
    return record


def run(cells: list[Cell], s: Settings, minutes: float | None = None) -> list[Cell]:
    """Run the cells in order, reusing finished ones; stop before a cell whose estimated
    time would overrun ``minutes``. Returns the cells left to do."""
    start = time.perf_counter()
    for i, cell in enumerate(cells):
        if is_done(cell, s):
            continue
        elapsed = (time.perf_counter() - start) / 60
        if minutes is not None and elapsed + ESTIMATE_MINUTES[cell.method] > minutes:
            return [c for c in cells[i:] if not is_done(c, s)]
        rec = run_cell(cell, s)
        line = {k: rec[k] for k in ("success_rate", "success_rate_cross", "success_rate_same_room")}
        print(json.dumps({"cell": cell.name, **line, "minutes": round((time.perf_counter() - start) / 60, 1)}),
              flush=True)
    return []


def aggregate(records: list[dict]) -> dict:
    """Per axis, per point and method: seeds, success rates, their mean and standard error
    over seeds, and the 95 % Wilson interval of all episodes pooled over seeds. The anchor
    appears on both axes."""
    out: dict = {"quality": {}, "size": {}}
    for axis in out:
        for point in (ANCHOR, *(QUALITY if axis == "quality" else SIZE)):
            for method in METHODS:
                rows = sorted((r for r in records if r["point"] == point.name and r["method"] == method),
                              key=lambda r: r["seed"])
                if not rows:
                    continue
                rates = np.array([r["success_rate"] for r in rows], dtype=float)
                k, n = sum(r["successes"] for r in rows), sum(r["n_pairs"] for r in rows)
                out[axis].setdefault(point.name, {"x": point.x(axis)})[method] = {
                    "seeds": [r["seed"] for r in rows],
                    "success_rates": rates.tolist(),
                    "mean": float(rates.mean()),
                    "sem": float(rates.std(ddof=1) / np.sqrt(len(rates))) if len(rates) > 1 else None,
                    "pooled_ci95": list(wilson_interval(k, n)),
                    "cross": [r["success_rate_cross"] for r in rows],
                    "same_room": [r["success_rate_same_room"] for r in rows],
                }
    return out


COLOURS = {"pldm": "tab:red", "gciql": "tab:orange", "gcbc": "tab:brown"}
LABELS = {"pldm": "PLDM (JEPA + MPPI)", "gciql": "GCIQL", "gcbc": "GCBC"}


def draw(summary: dict, path: Path) -> None:
    """Figure 4 of the paper, left and right: success rate against the good fraction and
    against the dataset size; mean over seeds, pooled 95 % interval shaded, seeds as dots."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, axis in zip(axes, ("quality", "size"), strict=True):
        points = sorted(summary[axis].values(), key=lambda p: p["x"])
        for method in METHODS:
            pts = [p for p in points if method in p]
            if not pts:
                continue
            x = np.array([p["x"] for p in pts])
            m = [p[method] for p in pts]
            ax.plot(x, [c["mean"] for c in m], "-o", ms=4, color=COLOURS[method], label=LABELS[method])
            ax.fill_between(x, [c["pooled_ci95"][0] for c in m], [c["pooled_ci95"][1] for c in m],
                            color=COLOURS[method], alpha=0.15, lw=0)
            for xi, c in zip(x, m, strict=True):
                ax.plot(np.full(len(c["success_rates"]), xi), c["success_rates"], ".", ms=3,
                        color=COLOURS[method], alpha=0.6)
        if axis == "quality":
            ax.set_xscale("symlog", linthresh=0.01)
            ax.set_xlabel("fraction of good (von Mises) trajectories, 3M transitions")
        else:
            ax.set_xscale("log")
            ax.set_xlabel("dataset size (transitions), good trajectories only")
        ax.set_ylim(0, 1)
        ax.set_ylabel("success rate")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Two-Rooms goal reaching, 100 pairs (half across the wall); shaded: pooled 95 % Wilson interval",
                 fontsize=10)
    fig.tight_layout()
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    fig.savefig(tmp, dpi=130)
    plt.close(fig)
    tmp.replace(path)


def summarise(cells: list[Cell], s: Settings) -> dict:
    """Aggregate every finished cell, write ``summary.json`` and the figure."""
    records = [load_record(c, s) for c in cells]
    summary = aggregate([r for r in records if r is not None])
    folder = s.root / "eval" / OUT
    write_json(folder / "summary.json", {"commit": commit(), "axes": summary})
    if any(summary.values()):
        draw(summary, folder / "data_sweep.png")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", action="append", choices=METHODS, help="default: all (repeatable)")
    p.add_argument("--minutes", type=float, default=None, help="stop before a cell that would overrun this budget")
    p.add_argument("--list", action="store_true", help="print the plan (done / to do) and exit")
    p.add_argument("--summary-only", action="store_true", help="only rebuild summary.json and the figure")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    s = Settings(root=data_dir(), device=a.device)
    cells = plan(tuple(a.method) if a.method else METHODS)
    if a.list:
        todo = [c for c in cells if not is_done(c, s)]
        for c in cells:
            print(f"{'done' if is_done(c, s) else 'todo'}  {c.name}")
        print(f"{len(todo)} cells to do, about {sum(ESTIMATE_MINUTES[c.method] for c in todo):.0f} min")
        return
    if not a.summary_only:
        left = run(cells, s, a.minutes)
        if left:
            print(json.dumps({"stopped": "budget", "cells_left": len(left), "next": left[0].name}), flush=True)
    summary = summarise(cells, s)
    print(json.dumps({axis: {p: {m: v[m]["mean"] for m in METHODS if m in v} for p, v in pts.items()}
                      for axis, pts in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
