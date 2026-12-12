"""Latent map against planner success (3.11): does a measure of the map predict success?

Population: every PLDM world model kept under ``$JEPA_MAZE_LAB_DATA``, with the success
rate its task already measured (nothing is retrained or re-planned):

- ``main``: the models judged on the benchmark of 3.4 (100 pairs, half across the wall):
  the loss ablation of 3.5, the PLDM cells of the data sweep of 3.6, the stitching
  datasets of 3.7 (T91 is 3.5's ``full``, so not counted twice) and the snapshots of the
  long run of 3.14;
- ``layouts``: the PLDM models of 3.8, judged on crossing pairs of other layouts, a
  different benchmark: success on the seen layouts against the measures on those
  layouts, and success on the unseen doors against the measures on the unseen doors.

Every model gets the measures of :mod:`jepa_maze_lab.latent_metrics` (encoder and
predictor apart), on the same frames and start states. Then each measure's Spearman
correlation with success, a bootstrap interval over models, the leave-one-out R^2 of
encoder measures, predictor measures and both, and the models the best measure gets wrong.

Outputs, under ``$JEPA_MAZE_LAB_DATA/eval/map``: ``models/<group>--<name>.json`` (measures
of one model, reused on the next run, so the script resumes), ``summary.json`` and
``map_vs_success.png`` (one scatter per measure).

    uv run python scripts/map_vs_success.py               # measure what is missing, then summarise
    uv run python scripts/map_vs_success.py --summary-only
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from jepa_maze_lab import data_dir  # noqa: E402
from jepa_maze_lab.env import Layout  # noqa: E402
from jepa_maze_lab.latent_metrics import (  # noqa: E402
    ENCODER,
    MapConfig,
    bootstrap_spearman,
    h1_measures,
    loo_r2,
    map_frames,
    map_measures,
    ranks,
)
from jepa_maze_lab.plan import write_json  # noqa: E402
from jepa_maze_lab.train import load_run, resolve_device  # noqa: E402

PREDICTOR = ("sensitivity_h1", "sensitivity_h4", "sensitivity_h16", "alignment_h16")
"""Predictor measures used in the table (alignment at short horizons is noisier and
says the same thing)."""

MEASURES = ENCODER + PREDICTOR
MIN_PER_FEATURE = 2
"""Models per coefficient below which a multi-measure leave-one-out fit is not reported."""
COLLAPSED_RANK = 2.0
"""RankMe under which an encoder counts as collapsed: its latent is about one point, so
the predictor's sensitivity, a ratio to the spread of true encodings, is undefined."""
SUCCESS = ("success_rate", "success_rate_cross", "success_rate_same_room")
GROUPS = ("ablation", "sweep", "stitching", "long")
COLORS = {"ablation": "tab:blue", "sweep": "tab:orange", "stitching": "tab:green", "long": "tab:red",
          "layouts": "tab:purple"}


@dataclass(frozen=True)
class Model:
    """One world model of the population, with its success rates as its task measured them."""

    group: str
    name: str
    path: Path
    success: dict
    layouts: tuple[Layout, ...]
    population: str = "main"
    seed: int = 0

    @property
    def key(self) -> str:
        return f"{self.group}--{self.name}"


def _main_success(record: dict) -> dict:
    return {k: record[k] for k in SUCCESS}


def population(root: Path) -> list[Model]:
    """Every PLDM model of the population under ``root``, in a fixed order."""
    default = (Layout(),)
    out: list[Model] = []
    for p in sorted((root / "eval" / "ablation").glob("*-s*.json")):
        r = json.loads(p.read_text())
        out.append(Model("ablation", p.stem, Path(r["run"]), _main_success(r), default, seed=r["seed"]))
    for p in sorted((root / "eval" / "sweep").glob("*-pldm-s*.json")):
        r = json.loads(p.read_text())
        out.append(Model("sweep", p.stem.replace("-pldm", ""), Path(r["model"]), _main_success(r), default,
                         seed=r["seed"]))
    for p in sorted((root / "eval" / "stitching").glob("*-pldm-s*.json")):
        r = json.loads(p.read_text())
        out.append(Model("stitching", p.stem.replace("-pldm", ""), Path(r["model"]["path"]), _main_success(r),
                         default, seed=r["seed"]))
    for p in sorted((root / "eval" / "long").glob("step-*.json"), key=lambda p: int(p.stem.split("-")[1])):
        r = json.loads(p.read_text())
        out.append(Model("long", p.stem, Path(r["model"]), _main_success(r), default, seed=r["seed"]))
    for folder in ("default", "long"):
        for p in sorted((root / "layouts" / folder / "cells").glob("pldm-*.json")):
            r = json.loads(p.read_text())
            name = p.stem if folder == "default" else f"{p.stem}-{r['train_config']['steps']}steps"
            seen = tuple(Layout(**x["layout"]) for x in r["seen"]["per_layout"])  # the layouts its benchmark used
            unseen = tuple(Layout(**d) for d in r["test_layouts"])
            path = root / "layouts" / folder / "models" / p.stem
            for split, lays in (("seen", seen), ("unseen", unseen)):
                out.append(Model(f"layouts-{split}", name, path, {"success_rate": r[split]["success_rate"]}, lays,
                                 population=f"layouts-{split}", seed=r["seed"]))
    return out


def commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    return out.stdout.strip() or "unknown"


def measure(model: Model, folder: Path, config: MapConfig, device: torch.device) -> dict:
    """The measures of one model, read from ``folder`` if already taken with ``config``."""
    path = folder / "models" / f"{model.key}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["map_config"] == json.loads(json.dumps(config.to_dict())):
            return saved
    start = time.perf_counter()
    net, _, _ = load_run(model.path, device=str(device))
    torch.manual_seed(config.seed)
    record = {
        "group": model.group, "name": model.name, "population": model.population, "seed": model.seed,
        "model": str(model.path), "success": model.success, "layouts": [lay.to_dict() for lay in model.layouts],
        "map_config": config.to_dict(), "commit": commit(), "device": str(device),
        "measures": map_measures(net, list(model.layouts), config),
        "seconds": round(time.perf_counter() - start, 1),
    }
    write_json(path, record)
    del net
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return record


def correlate(records: list[dict], success_key: str = "success_rate", n_boot: int = 10_000) -> dict:
    """Per measure: Spearman correlation with success and its bootstrap interval; then the
    leave-one-out R^2 of encoder, predictor and both, and the best measure's worst misses."""
    y = np.array([r["success"][success_key] for r in records])
    x = {m: np.array([r["measures"][m] for r in records]) for m in MEASURES}
    table = {}
    for m in MEASURES:
        rho, lo, hi = bootstrap_spearman(x[m], y, n_boot=n_boot)
        table[m] = {"rho": rho, "ci95": [lo, hi], "loo_r2": loo_r2(x[m][:, None], y)}
    sets = {"encoder": list(ENCODER), "predictor": list(PREDICTOR), "encoder+predictor": list(MEASURES)}
    # A fit on several measures needs several models per coefficient; below that, none.
    combined = {name: loo_r2(np.column_stack([x[m] for m in cols]), y) if len(y) >= MIN_PER_FEATURE * (len(cols) + 1)
                else None for name, cols in sets.items()}
    best = max(MEASURES, key=lambda m: table[m]["rho"])
    # Misses of the best measure: models whose success rank is far from their measure rank.
    gap = (ranks(y) - ranks(x[best])) / max(len(y) - 1, 1)
    misses = [
        {"model": f"{records[i]['group']}/{records[i]['name']}", "success": float(y[i]), best: float(x[best][i]),
         "rank_gap": float(gap[i]), **{m: records[i]["measures"][m] for m in MEASURES if m != best}}
        for i in np.argsort(-np.abs(gap))[:8]
    ]
    return {"n": len(records), "success": success_key, "table": table, "loo_r2": combined, "best": best,
            "misses": misses}


def good_encoder_split(records: list[dict], key: str = "geodesic_local") -> tuple[list[dict], list[dict]]:
    """Models above / at or below the median of an encoder measure (a split fixed in advance:
    among models whose map is good, does the predictor still decide success?)."""
    values = np.array([r["measures"][key] for r in records])
    med = np.median(values)
    return [r for r, v in zip(records, values) if v > med], [r for r, v in zip(records, values) if v <= med]


def truth_measures(config: MapConfig) -> dict:
    """H1 of the true positions of the frames, Two-Rooms default layout: the reference a
    faithful map would show (its bars come from sampling around the wall, not a real hole)."""
    _, pos = map_frames(Layout(), config.n_frames, config.seed)
    return h1_measures(pos, config.h1)


def summarise(records: list[dict], n_boot: int = 10_000, truth: dict | None = None) -> dict:
    main = [r for r in records if r["population"] == "main"]
    out: dict = {"commit": commit(), "populations": {}}
    if truth is not None:
        out["truth"] = truth
    if main:
        good, _ = good_encoder_split(main)
        alive = [r for r in main if r["measures"]["rankme"] >= COLLAPSED_RANK]
        out["populations"]["main"] = correlate(main, n_boot=n_boot)
        out["populations"]["main-not-collapsed"] = correlate(alive, n_boot=n_boot)
        out["populations"]["main-cross"] = correlate(main, "success_rate_cross", n_boot=n_boot)
        out["populations"]["main-good-encoder"] = correlate(good, n_boot=n_boot)
    for split in ("seen", "unseen"):
        rows = [r for r in records if r["population"] == f"layouts-{split}"]
        if len(rows) > 2:
            out["populations"][f"layouts-{split}"] = correlate(rows, n_boot=n_boot)
    out["models"] = [{"model": f"{r['group']}/{r['name']}", "population": r["population"], **r["success"],
                      **{m: r["measures"][m] for m in MEASURES}} for r in records]
    return out


LABELS = {
    "rankme": "encoder: effective rank (RankMe)",
    "probe_r2": "encoder: position probe R^2",
    "geodesic_global": "encoder: Spearman latent vs geodesic, all pairs",
    "geodesic_local": "encoder: same, pairs under 15 px",
    "wall_gap": "encoder: Spearman geodesic minus euclidean (wall seen)",
    "h1_longest_k10": "encoder: longest H1 bar, kNN k=10 (spurious loop)",
    "sensitivity_h1": "predictor: action sensitivity, H=1",
    "sensitivity_h4": "predictor: action sensitivity, H=4",
    "sensitivity_h16": "predictor: action sensitivity, H=16",
    "alignment_h16": "predictor: alignment, H=16",
}


def draw(records: list[dict], summary: dict, path: Path) -> None:
    """One scatter per measure, success against measure, coloured by source task; the
    3.8 models (other benchmark) as hollow markers, seen and unseen."""
    fig, axes = plt.subplots(2, len(ENCODER), figsize=(5 * len(ENCODER), 9.5))
    panels = list(zip(axes[0], ENCODER)) + list(zip(axes[1], PREDICTOR))
    for ax in axes[1, len(PREDICTOR):]:
        ax.axis("off")
    main = summary["populations"].get("main", {}).get("table", {})
    for ax, m in panels:
        for r in records:
            pop = r["population"]
            x, y = r["measures"][m], r["success"]["success_rate"]
            if pop == "main":
                ax.scatter(x, y, s=28, color=COLORS[r["group"]], alpha=0.85)
            else:
                ax.scatter(x, y, s=34, facecolors="none", edgecolors=COLORS["layouts"],
                           marker="o" if pop.endswith("seen") and not pop.endswith("unseen") else "^")
        if m in main:
            rho, (lo, hi) = main[m]["rho"], main[m]["ci95"]
            ax.set_title(f"{LABELS[m]}\nmain: rho = {rho:.2f} [{lo:.2f} ; {hi:.2f}]", fontsize=9)
        if m == "rankme":
            ax.set_xscale("log")
        if m == "h1_longest_k10" and "truth" in summary:
            ax.axvline(summary["truth"]["h1_longest_k10"], color="k", ls="--", lw=1, label="true positions")
            ax.legend(fontsize=8, loc="upper right")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("planner success rate")
    handles = [plt.Line2D([], [], ls="", marker="o", color=COLORS[g], label=f"{g} (3.4 benchmark)") for g in GROUPS]
    handles += [plt.Line2D([], [], ls="", marker="o", mfc="none", color=COLORS["layouts"], label="3.8, seen layouts"),
                plt.Line2D([], [], ls="", marker="^", mfc="none", color=COLORS["layouts"], label="3.8, unseen doors")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9)
    fig.suptitle("PLDM latent map against MPPI success: encoder measures (top), predictor measures (bottom)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    fig.savefig(tmp, dpi=120)
    plt.close(fig)
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary-only", action="store_true", help="only rebuild summary.json and the figure")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="map", help="folder under $JEPA_MAZE_LAB_DATA/eval")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    root = data_dir()
    folder = root / "eval" / a.out
    config = MapConfig()
    models = population(root)
    if a.summary_only:
        records = [json.loads((folder / "models" / f"{m.key}.json").read_text()) for m in models
                   if (folder / "models" / f"{m.key}.json").exists()]
    else:
        device = resolve_device(a.device)
        records = []
        for i, m in enumerate(models):
            records.append(measure(m, folder, config, device))
            print(json.dumps({"i": i + 1, "of": len(models), "model": m.key, "seconds": records[-1]["seconds"]}),
                  flush=True)
    summary = summarise(records, truth=truth_measures(config))
    write_json(folder / "summary.json", summary)
    draw(records, summary, folder / "map_vs_success.png")
    for name, pop in summary["populations"].items():
        print(f"== {name} (n={pop['n']}, {pop['success']}) best: {pop['best']}  loo_r2: "
              + ", ".join(f"{k} {v:.2f}" for k, v in pop["loo_r2"].items() if v is not None))
        for m, row in pop["table"].items():
            print(f"  {m:18s} rho {row['rho']:+.2f} [{row['ci95'][0]:+.2f} ; {row['ci95'][1]:+.2f}]  loo_r2 {row['loo_r2']:+.2f}")


if __name__ == "__main__":
    main()
