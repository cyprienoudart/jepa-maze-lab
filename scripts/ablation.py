"""Loss-term ablation of PLDM (Sobal et al. 2025, appendix D.1.2), on Two-Rooms.

Trains one world model per (variant, seed) with :func:`jepa_maze_lab.train.train`, each
variant dropping (or adding) one term of the objective, measures its embeddings (standard
deviation, effective rank, linear position probe) and its goal-reaching success rate with
the latent MPPI planner and the benchmark of :mod:`jepa_maze_lab.plan`, then aggregates
the seeds next to the paper's numbers.

Outputs, all under ``$JEPA_MAZE_LAB_DATA``:

- ``runs/<out>/<variant>-s<seed>/``: the model, as :func:`save_run` writes it;
- ``eval/<out>/<variant>-s<seed>.json``: training measures, success rate, one record per pair;
- ``eval/<out>/summary.json`` and ``eval/<out>/ablation.png``: per-variant means over seeds.

A cell whose model or evaluation already exists is reused, so the sweep can be split
over several sessions (for instance one seed at a time) and the summary rebuilt at the end.

    uv run python scripts/ablation.py --seed 0                 # every variant, seed 0
    uv run python scripts/ablation.py --seed 1 --seed 2        # the other seeds
    uv run python scripts/ablation.py --variant full-first --variant no-time-first  # controls
    uv run python scripts/ablation.py --summary-only           # table and figure only
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from jepa_maze_lab import data_dir  # noqa: E402
from jepa_maze_lab.data import META, CollectConfig, Trajectories  # noqa: E402
from jepa_maze_lab.env import Layout  # noqa: E402
from jepa_maze_lab.losses import LossWeights  # noqa: E402
from jepa_maze_lab.plan import EvalConfig, MPPIConfig, MPPIPlanner, evaluate, wilson_interval, write_json  # noqa: E402
from jepa_maze_lab.train import EMBEDDINGS, MODEL, TrainConfig, load_run, resolve_device, save_run, train  # noqa: E402

FULL = LossWeights()
OMEGA = 1.0
"""IDM weight of the ``idm`` variant. PLDM's Two-Rooms objective has omega = 0, so the
paper's "omega = 0" row is its full model; here the opposite question: does adding it help?"""

VARIANTS: dict[str, LossWeights] = {
    "full": FULL,
    "no-var": replace(FULL, alpha=0.0),
    "no-cov": replace(FULL, beta=0.0),
    "no-time": replace(FULL, delta=0.0),
    "idm": replace(FULL, omega=OMEGA),
    "pred-only": LossWeights(alpha=0.0, beta=0.0, delta=0.0, omega=0.0),
    "full-first": replace(FULL, regularise_first_only=True),
    "no-time-first": replace(FULL, delta=0.0, regularise_first_only=True),
}
"""Objective of each variant: the full PLDM objective with one term changed, the
prediction loss alone (the collapsed model of 3.3), and two controls with ``L_var`` and
``L_cov`` on the first encoding only, as PLDM's code applies them: do they explain why
dropping ``L_time-sim`` costs the paper more than it costs us?"""

PAPER: dict[str, tuple[float, float] | None] = {
    "full": (0.980, 0.015),
    "no-var": (0.134, 0.092),
    "no-cov": (0.292, 0.044),
    "no-time": (0.710, 0.030),
    "idm": (0.980, 0.015),  # the paper's "omega = 0" row, i.e. its full model
    "pred-only": None,
    "full-first": (0.980, 0.015),  # the paper's full model, regularised the same way
    "no-time-first": (0.710, 0.030),  # the paper's delta = 0 row
}
"""Two-Rooms success rate, mean and standard deviation over seeds (PLDM, appendix D.1.2)."""

MEASURES = (
    "success_rate", "success_rate_cross", "success_rate_same_room",
    "std", "rankme", "probe_r2", "pred_mse", "distance_agreement", "local_agreement",
)


def cell_name(variant: str, seed: int) -> str:
    return f"{variant}-s{seed}"


def commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    return out.stdout.strip() or "unknown"


def free_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_cell(
    variant: str,
    seed: int,
    base: TrainConfig,
    traj: Trajectories,
    layout: Layout,
    eval_cfg: EvalConfig,
    mppi_cfg: MPPIConfig,
    root: Path,
    out: str,
    device: torch.device,
) -> dict:
    """Train (or reload) and evaluate one (variant, seed); return and write its record."""
    name = cell_name(variant, seed)
    run_dir = root / "runs" / out / name
    path = root / "eval" / out / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    if (run_dir / MODEL).exists():
        model, config, metrics = load_run(run_dir, device=str(device))
    else:
        config = replace(base, seed=seed, loss=VARIANTS[variant])
        result = train(config, traj, progress=lambda e: print(json.dumps({"cell": name, **e}), flush=True))
        save_run(result, run_dir)
        metrics = result.metrics
        model = result.model.to(device).eval()
        del result
    start = time.perf_counter()
    res = evaluate(MPPIPlanner(model, mppi_cfg, device=device), layout, eval_cfg)
    res.pop("paths")
    record = {
        "variant": variant,
        "seed": seed,
        "run": str(run_dir),
        "train_config": config.to_dict(),
        "train_metrics": metrics,
        "planner": {"type": "mppi", **mppi_cfg.to_dict(), "cost": "goal_distance"},
        "device": str(device),
        "commit": commit(),
        "eval_seconds": round(time.perf_counter() - start, 1),
        **res,
    }
    write_json(path, record)
    del model
    free_memory()
    return record


def geodesic(layout: Layout, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest-path length between positions ``a`` and ``b`` (n, 2) of a point agent:
    the straight line inside one room, else the broken line through the door, bent at
    the doorway point closest to where the straight line meets the wall."""
    cross = layout.room(a) * layout.room(b) < 0
    dx = np.where(cross, b[:, 0] - a[:, 0], 1.0)
    y = a[:, 1] + (layout.wall_x - a[:, 0]) / dx * (b[:, 1] - a[:, 1])
    door = np.stack([np.full(len(a), float(layout.wall_x)), np.clip(y, layout.door_low + 0.5, layout.door_high - 0.5)], 1)
    via = np.linalg.norm(a - door, axis=1) + np.linalg.norm(door - b, axis=1)
    return np.where(cross, via, np.linalg.norm(a - b, axis=1))


def ranks(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x)).astype(float)


LOCAL_RADIUS = 15.0
"""Geodesic distance, in pixels, under which a pair of frames counts as local (about half
a room): MPPI follows the cost from the current state, so local order matters most."""


def distance_agreement(
    z: np.ndarray, pos: np.ndarray, layout: Layout, max_geodesic: float | None = None,
    n: int = 50_000, seed: int = 0, chunk: int = 10_000,
) -> float:
    """Spearman correlation between latent and geodesic distances over ``n`` random pairs
    of frames (only those closer than ``max_geodesic``, if given): how well the planner's
    cost, the distance to the goal embedding, orders states by how far they really are.
    1 is a perfect order, 0 none."""
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(z), n), rng.integers(0, len(z), n)
    geo = geodesic(layout, pos[i], pos[j])
    keep = np.ones(n, bool) if max_geodesic is None else geo < max_geodesic
    i, j, geo = i[keep], j[keep], geo[keep]
    latent = np.concatenate([np.linalg.norm(z[i[k : k + chunk]] - z[j[k : k + chunk]], axis=1)
                             for k in range(0, len(i), chunk)])
    return float(np.corrcoef(ranks(latent), ranks(geo))[0, 1])


def flat(record: dict) -> dict:
    """The measures of one record, success rates and embedding measures side by side
    (the distance agreements only once :func:`summarise` has added them)."""
    m = record["train_metrics"]
    return {k: record[k] if k in record else m[k] for k in MEASURES if k in record or k in m}


def aggregate(records: list[dict]) -> dict:
    """Per variant (in :data:`VARIANTS` order): seeds, mean and standard deviation of every
    measure over seeds, the pooled 95 % Wilson interval of the success rate, and the paper."""
    out = {}
    for variant in VARIANTS:
        rows = sorted((r for r in records if r["variant"] == variant), key=lambda r: r["seed"])
        if not rows:
            continue
        values = {k: np.array([flat(r)[k] for r in rows], dtype=float) for k in MEASURES}
        k, n = sum(r["successes"] for r in rows), sum(r["n_pairs"] for r in rows)
        out[variant] = {
            "seeds": [r["seed"] for r in rows],
            "weights": rows[0]["train_config"]["loss"],
            "per_seed": {k: v.tolist() for k, v in values.items()},
            "mean": {k: float(v.mean()) for k, v in values.items()},
            "std": {k: float(v.std(ddof=1)) if len(v) > 1 else 0.0 for k, v in values.items()},
            "pooled_ci95": list(wilson_interval(k, n)),
            "paper": PAPER[variant],
        }
    return out


def draw(summary: dict, path: Path) -> None:
    """Success rate next to the paper's, and the embedding measures, one bar per variant."""
    names = list(summary)
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 6, figsize=(24, 4.2), gridspec_kw={"width_ratios": [2, 1, 1, 1, 1, 1]})
    ax = axes[0]
    ours = [summary[v]["mean"]["success_rate"] for v in names]
    ours_err = [summary[v]["std"]["success_rate"] for v in names]
    ax.bar(x - 0.2, ours, 0.4, yerr=ours_err, capsize=3, color="tab:blue", label="ours (mean, sd over seeds)")
    for i, v in enumerate(names):
        ax.plot(np.full(len(summary[v]["seeds"]), i - 0.2), summary[v]["per_seed"]["success_rate"], "k.", ms=4)
    paper = [summary[v]["paper"] for v in names]
    ax.bar(
        x[[p is not None for p in paper]] + 0.2, [p[0] for p in paper if p], 0.4,
        yerr=[p[1] for p in paper if p], capsize=3, color="tab:orange", label="PLDM, appendix D.1.2",
    )
    ax.set_ylim(0, 1.2)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("success rate")
    ax.set_title("Goal reaching, Two-Rooms (paper's idm bar: its omega = 0 row)", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", ncol=2)
    for ax, key, label, log in (
        (axes[1], "std", "embedding std (mean over dims)", True),
        (axes[2], "rankme", "effective rank (RankMe)", False),
        (axes[3], "probe_r2", "position probe R^2", False),
        (axes[4], "distance_agreement", "latent vs geodesic distance, all pairs", False),
        (axes[5], "local_agreement", f"same, pairs under {LOCAL_RADIUS:.0f} px", False),
    ):
        ax.bar(x, [summary[v]["mean"][key] for v in names], 0.6, yerr=[summary[v]["std"][key] for v in names],
               capsize=3, color="tab:gray")
        if log:
            ax.set_yscale("log")
        ax.set_title(label, fontsize=10)
    for ax in axes:
        ax.set_xticks(x, names, rotation=30, ha="right", fontsize=8)
    fig.tight_layout()
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    fig.savefig(tmp, dpi=130)
    plt.close(fig)
    tmp.replace(path)


def summarise(root: Path, out: str, layout: Layout) -> dict:
    """Aggregate every record under ``eval/<out>``, write the summary and the figure.

    ``distance_agreement`` and ``local_agreement`` are measured here, on the held-out embeddings each run saved
    (``embeddings.npz``), so it covers every cell whatever code version trained it."""
    folder = root / "eval" / out
    records = [json.loads(p.read_text()) for p in sorted(folder.glob("*-s*.json"))]
    for r in records:
        saved = np.load(Path(r["run"]) / EMBEDDINGS)
        z, pos = saved["embeddings"], saved["positions"]
        r["distance_agreement"] = distance_agreement(z, pos, layout)
        r["local_agreement"] = distance_agreement(z, pos, layout, max_geodesic=LOCAL_RADIUS)
    summary = aggregate(records)
    write_json(folder / "summary.json", {"commit": commit(), "variants": summary})
    if summary:
        draw(summary, folder / "ablation.png")
    return summary


def parse_args() -> argparse.Namespace:
    e, m, t = EvalConfig(), MPPIConfig(), TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", action="append", choices=list(VARIANTS), help="default: all (repeatable)")
    p.add_argument("--seed", action="append", type=int, help="training seed, default 0, 1, 2 (repeatable)")
    p.add_argument("--out", default="ablation", help="folder under $JEPA_MAZE_LAB_DATA/runs and /eval")
    p.add_argument("--summary-only", action="store_true", help="only rebuild summary.json and the figure")
    p.add_argument("--dataset", default=t.dataset)
    p.add_argument("--steps", type=int, default=t.steps)
    p.add_argument("--device", default="auto")
    p.add_argument("--pairs", type=int, default=e.n_pairs)
    p.add_argument("--horizon", type=int, default=m.horizon)
    p.add_argument("--samples", type=int, default=m.samples)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    root = data_dir()
    if not a.summary_only:
        device = resolve_device(a.device)
        traj = Trajectories.load(root / "datasets" / a.dataset)
        base = TrainConfig(dataset=a.dataset, steps=a.steps, device=a.device)
        eval_cfg = EvalConfig(n_pairs=a.pairs)
        mppi_cfg = MPPIConfig(horizon=a.horizon, samples=a.samples)
        for seed in a.seed or [0, 1, 2]:
            for variant in a.variant or list(VARIANTS):
                rec = run_cell(variant, seed, base, traj, traj.layout, eval_cfg, mppi_cfg, root, a.out, device)
                line = {k: round(v, 4) for k, v in flat(rec).items() if v is not None}
                print(json.dumps({"cell": cell_name(variant, seed), **line}), flush=True)
    meta = json.loads((root / "datasets" / a.dataset / META).read_text())
    summary = summarise(root, a.out, CollectConfig.from_dict(meta["config"]).layout)
    print(json.dumps({v: {"mean": s["mean"], "std": s["std"], "paper": s["paper"]} for v, s in summary.items()},
                     indent=2))


if __name__ == "__main__":
    main()
