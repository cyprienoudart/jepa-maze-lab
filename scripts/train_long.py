"""Long training of PLDM on random data (quality 0), resumable, measured along the way.

3.6 found PLDM at 9 % on Two-Rooms with random data only (good fraction 0), against
about 78 % in the paper (figure 4, left), and its predictor ignoring the action. This
script trains the same world model (same dataset, encoder, losses and seed as the 3.6
cell ``quality-0-s0``) for many more steps, and measures it at several step counts:

- every ``--probe-every`` steps, the action sensitivity probe of
  :mod:`jepa_maze_lab.diagnostics` on the held-out trajectories (a few seconds);
- at every milestone of ``--milestones``, a snapshot of the model and the success rate
  of latent MPPI on the benchmark of :mod:`jepa_maze_lab.plan` (same planner and pairs
  as 3.6, about 12 minutes each).

One run, one cosine schedule over the last milestone: earlier milestones are snapshots of
that run, taken at a higher learning rate than a run that would stop there.

The run survives a reboot: the full training state is saved every ``--save-every`` steps
(``state.pt``), snapshots and evaluations are written once and reused, and the same
command resumes where it stopped. ``--minutes`` stops it cleanly at a save point.

Outputs, under ``$JEPA_MAZE_LAB_DATA``:

- ``runs/long/quality-0-s0/state.pt`` and ``runs/long/quality-0-s0/step-<n>/`` (:func:`save_run`);
- ``eval/long/probe.json``: one sensitivity record per probe;
- ``eval/long/step-<n>.json``: success rate, sensitivity and training measures of a milestone;
- ``eval/long/reference.json``: the same probe on the models of 3.5 (default data) and
  3.6 (quality 0, 2000 steps), with their success rates;
- ``eval/long/summary.json`` and ``eval/long/long_train.png``.

    uv run python scripts/train_long.py --reference           # CPU, about a minute
    nohup uv run python scripts/train_long.py >> $JEPA_MAZE_LAB_DATA/eval/long/run.log 2>&1 &
    uv run python scripts/train_long.py --summary-only        # table and figure only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import data_sweep  # noqa: E402

from jepa_maze_lab import data_dir  # noqa: E402
from jepa_maze_lab.data import Trajectories  # noqa: E402
from jepa_maze_lab.diagnostics import SensitivityConfig, action_sensitivity  # noqa: E402
from jepa_maze_lab.plan import MPPIPlanner, evaluate, write_json  # noqa: E402
from jepa_maze_lab.train import MODEL, Trainer, load_run, resolve_device, save_run, split  # noqa: E402

OUT = "long"
CELL = data_sweep.Cell(data_sweep.Point("quality", 0.0), "pldm", 0)
"""The 3.6 cell this run extends: random data only, seed 0."""
MILESTONES = (5_000, 10_000, 20_000, 30_000)
"""Step counts measured by MPPI; the last one is the length of the schedule. 3.6 trained
2000 steps; 30k steps (about 100 minutes of MPS) plus four evaluations fit a 3 h slot."""
PAPER_RANDOM = 0.78
"""PLDM's success rate on random data in the paper (figure 4 left, good fraction 0)."""
REFERENCE_RUNS = {
    "default": [(f"ablation/full-s{s}", f"ablation/full-s{s}.json") for s in (0, 1, 2)],
    "quality-0-2k": [(f"sweep/quality-0-s{s}", f"sweep/quality-0-pldm-s{s}.json") for s in (0, 1, 2)],
}
"""Models probed for reference (run folder under ``runs/``, evaluation under ``eval/``):
3.5's full objective on the default data, 3.6's quality 0 cells (2000 steps)."""
SUMMARY_KEYS = ("success_rate", "ci95", "successes", "n_pairs", "success_rate_cross", "success_rate_same_room",
                "mean_final_distance")


@dataclass
class Settings:
    """Paths and schedule; tests shrink it."""

    root: Path
    sweep: data_sweep.Settings
    cell: data_sweep.Cell = CELL
    """The dataset and seed trained on (the 3.6 cell whose run this extends)."""
    milestones: tuple[int, ...] = MILESTONES
    save_every: int = 500
    probe_every: int = 500
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)

    @property
    def run_dir(self) -> Path:
        return self.root / "runs" / OUT / f"{self.cell.point.name}-s{self.cell.seed}"

    @property
    def eval_dir(self) -> Path:
        return self.root / "eval" / OUT

    def snapshot(self, step: int) -> Path:
        return self.run_dir / f"step-{step}"

    def eval_path(self, step: int) -> Path:
        return self.eval_dir / f"step-{step}.json"

    def train_config(self):
        """3.6's config for the cell, with the schedule stretched to the last milestone."""
        base = self.sweep.world_model
        return replace(base, dataset=self.cell.point.dataset(self.cell.seed), seed=self.cell.seed, device=self.sweep.device,
                       steps=max(self.milestones))


def log(**kw) -> None:
    print(json.dumps(kw), flush=True)


def read_probes(s: Settings) -> list[dict]:
    path = s.eval_dir / "probe.json"
    return json.loads(path.read_text())["probes"] if path.exists() else []


def probe(trainer: Trainer, s: Settings) -> dict:
    """Probe the model being trained, record it in ``probe.json`` and return the record."""
    res = action_sensitivity(trainer.model, trainer.held, s.sensitivity, device=trainer.device)
    rec = {"step": trainer.step, **res}
    probes = [p for p in read_probes(s) if p["step"] < trainer.step] + [rec]
    write_json(s.eval_dir / "probe.json", {"probes": probes})
    return rec


def trainer(traj: Trajectories, s: Settings) -> Trainer:
    """Resume the saved run, or start one. A saved run of another config is refused."""
    path = s.run_dir / "state.pt"
    config = s.train_config()
    if not path.exists():
        return Trainer(config, traj)
    t = Trainer.load(path, traj)
    if t.config != config:
        raise ValueError(f"{path} was trained with {t.config}, this run expects {config}")
    # Probes taken after the last save belong to steps that will be trained again.
    write_json(s.eval_dir / "probe.json", {"probes": [p for p in read_probes(s) if p["step"] <= t.step]})
    return t


def evaluate_snapshot(step: int, traj: Trajectories, s: Settings) -> dict:
    """MPPI success rate and sensitivity of the snapshot at ``step``; written once."""
    path = s.eval_path(step)
    if path.exists():
        return json.loads(path.read_text())
    device = resolve_device(s.sweep.device)
    model, config, metrics = load_run(s.snapshot(step), device=str(device))
    _, held = split(traj, config.holdout_fraction, config.split_seed)
    sens = action_sensitivity(model, held, s.sensitivity, device=device)
    start = time.perf_counter()
    res = evaluate(MPPIPlanner(model, s.sweep.mppi, device=device), traj.layout, s.sweep.eval)
    res.pop("paths")
    record = {
        "step": step, "schedule_steps": config.steps, "dataset": config.dataset, "seed": config.seed,
        "model": str(s.snapshot(step)), "train_config": config.to_dict(), "train_metrics": metrics,
        "planner": {"type": "mppi", **s.sweep.mppi.to_dict(), "cost": "goal_distance"},
        "sensitivity": sens, "device": str(device), "commit": data_sweep.commit(),
        "eval_seconds": round(time.perf_counter() - start, 1), **res,
    }
    write_json(path, record)
    data_sweep.free_memory()
    return record


def run(s: Settings, minutes: float | None = None) -> bool:
    """Train to every milestone, snapshot and evaluate it. Returns True when every
    milestone is measured, False when ``minutes`` ran out (state saved)."""
    start = time.perf_counter()
    traj = data_sweep.dataset(s.cell, s.sweep)
    t = None
    for m in sorted(s.milestones):
        if s.eval_path(m).exists():
            continue
        if not (s.snapshot(m) / MODEL).exists():
            t = t or trainer(traj, s)
            if t.step > m:
                raise ValueError(f"the run is at step {t.step}, past milestone {m} whose snapshot is missing")
            log(event="train", from_step=t.step, to_step=m, schedule=t.config.steps)
            while t.step < m:
                if minutes is not None and (time.perf_counter() - start) / 60 > minutes:
                    log(event="stopped", reason="budget", step=t.step)
                    return False
                nxt = min(m, (t.step // s.save_every + 1) * s.save_every)
                t.run(nxt, progress=lambda e: log(event="step", **e))
                if t.step % s.probe_every == 0 or t.step == m:
                    rec = probe(t, s)
                    log(event="probe", step=t.step,
                        **{f"sensitivity_h{h}": v["sensitivity"] for h, v in rec["horizons"].items()})
                t.save(s.run_dir / "state.pt")
            save_run(t.result(), s.snapshot(m))
            log(event="snapshot", step=m)
        rec = evaluate_snapshot(m, traj, s)
        log(event="eval", step=m, success_rate=rec["success_rate"], minutes=round((time.perf_counter() - start) / 60, 1))
    return True


def reference(s: Settings) -> dict:
    """Probe the reference models (CPU) and gather their success rates; write ``reference.json``."""
    out: dict = {}
    for name, runs in REFERENCE_RUNS.items():
        rows = []
        for run_name, eval_name in runs:
            model, config, _ = load_run(s.root / "runs" / run_name)
            _, held = split(Trajectories.load(s.root / "datasets" / config.dataset), config.holdout_fraction,
                            config.split_seed)
            rec = json.loads((s.root / "eval" / eval_name).read_text())
            rows.append({"run": run_name, "dataset": config.dataset, "steps": config.steps,
                         **{k: rec[k] for k in SUMMARY_KEYS}, "sensitivity": action_sensitivity(model, held, s.sensitivity)})
            log(event="reference", run=run_name, success_rate=rec["success_rate"],
                **{f"sensitivity_h{h}": v["sensitivity"] for h, v in rows[-1]["sensitivity"]["horizons"].items()})
        out[name] = rows
    write_json(s.eval_dir / "reference.json", {"commit": data_sweep.commit(), "models": out})
    return out


def horizon_series(records: list[dict], key: str) -> dict[str, list[float]]:
    return {h: [r["horizons"][h][key] for r in records] for h in records[0]["horizons"]} if records else {}


def summarise(s: Settings) -> dict:
    """Gather milestones, probes and references into ``summary.json`` and the figure."""
    milestones = [json.loads(s.eval_path(m).read_text()) for m in sorted(s.milestones) if s.eval_path(m).exists()]
    probes = read_probes(s)
    ref_path = s.eval_dir / "reference.json"
    refs = json.loads(ref_path.read_text())["models"] if ref_path.exists() else {}
    sweep_summary = s.root / "eval" / data_sweep.OUT / "summary.json"
    gciql = None
    if sweep_summary.exists():
        point = json.loads(sweep_summary.read_text())["axes"]["quality"].get(s.cell.point.name, {})
        gciql = point.get("gciql", {}).get("mean")

    def ref_summary(rows: list[dict]) -> dict:
        sens = [r["sensitivity"] for r in rows]
        return {"steps": rows[0]["steps"], "success_rates": [r["success_rate"] for r in rows],
                "success_rate": float(np.mean([r["success_rate"] for r in rows])),
                "sensitivity": {h: float(np.mean(v)) for h, v in horizon_series(sens, "sensitivity").items()},
                "alignment": {h: float(np.mean(v)) for h, v in horizon_series(sens, "alignment").items()}}

    summary = {
        "commit": data_sweep.commit(),
        "milestones": [{"step": r["step"], **{k: r[k] for k in SUMMARY_KEYS},
                        "sensitivity": {h: v["sensitivity"] for h, v in r["sensitivity"]["horizons"].items()},
                        "alignment": {h: v["alignment"] for h, v in r["sensitivity"]["horizons"].items()},
                        "pred_mse": r["train_metrics"]["pred_mse"]} for r in milestones],
        "probes": {"steps": [p["step"] for p in probes], "sensitivity": horizon_series(probes, "sensitivity"),
                   "alignment": horizon_series(probes, "alignment")},
        "references": {name: ref_summary(rows) for name, rows in refs.items()},
        "paper_random": PAPER_RANDOM,
        "gciql_random": gciql,
    }
    write_json(s.eval_dir / "summary.json", summary)
    if milestones or probes:
        draw(summary, s.eval_dir / "long_train.png")
    return summary


def draw(summary: dict, path: Path) -> None:
    """Left: MPPI success rate against training steps; right: action sensitivity of the
    predictor against training steps, per horizon. References as markers and lines."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    refs = summary["references"]
    ms = summary["milestones"]
    if ms:
        x = [m["step"] for m in ms]
        left.plot(x, [m["success_rate"] for m in ms], "-o", color="tab:red", label="PLDM, random data, this run")
        left.fill_between(x, [m["ci95"][0] for m in ms], [m["ci95"][1] for m in ms], color="tab:red", alpha=0.15, lw=0)
    if "quality-0-2k" in refs:
        r = refs["quality-0-2k"]
        left.plot([r["steps"]] * len(r["success_rates"]), r["success_rates"], "s", color="tab:red", mfc="none",
                  label="PLDM, random data, 2000 steps (3.6)")
    if "default" in refs:
        left.axhline(refs["default"]["success_rate"], color="tab:blue", ls=":", label="PLDM, default data (3.5)")
    left.axhline(summary["paper_random"], color="black", ls="--", label="PLDM, random data, paper (~78 %)")
    if summary["gciql_random"] is not None:
        left.axhline(summary["gciql_random"], color="tab:orange", ls="--", label="GCIQL, random data (3.6)")
    left.set_ylim(0, 1)
    left.set_ylabel("success rate (100 pairs)")
    left.legend(fontsize=7, loc="lower right")

    colours = {"1": "tab:gray", "4": "tab:green", "16": "tab:purple"}
    probes = summary["probes"]
    for h, values in probes["sensitivity"].items():
        c = colours.get(h, None)
        right.plot(probes["steps"], values, "-", color=c, label=f"H={h}, this run")
        if "default" in refs:
            right.axhline(refs["default"]["sensitivity"][h], color=c, ls=":", lw=1)
        if "quality-0-2k" in refs:
            right.plot([refs["quality-0-2k"]["steps"]], [refs["quality-0-2k"]["sensitivity"][h]], "s", color=c,
                       mfc="none")
    right.set_ylim(0, 1.1)
    right.set_ylabel("action sensitivity (predicted / true spread)")
    right.legend(fontsize=7, title="dotted: default data (3.5); square: 3.6", title_fontsize=7, loc="lower right")
    ticks = [500, 1000, 2000, 5000, 10_000, 20_000, 30_000]
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{t / 1000:g}k" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("training steps (batch 64, horizon 16)")
        ax.grid(alpha=0.3)
    fig.suptitle("PLDM on random Two-Rooms data: longer training, success and use of the action", fontsize=10)
    fig.tight_layout()
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    fig.savefig(tmp, dpi=130)
    plt.close(fig)
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--minutes", type=float, default=None, help="stop at a save point past this budget")
    p.add_argument("--reference", action="store_true", help="only probe the reference models (CPU)")
    p.add_argument("--summary-only", action="store_true", help="only rebuild summary.json and the figure")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    root = data_dir()
    s = Settings(root=root, sweep=data_sweep.Settings(root=root, device=a.device))
    if a.reference:
        reference(s)
    elif not a.summary_only:
        done = run(s, a.minutes)
        log(event="finished" if done else "paused")
    summary = summarise(s)
    print(json.dumps({"milestones": [{k: m[k] for k in ("step", "success_rate", "sensitivity")}
                                     for m in summary["milestones"]],
                      "references": {k: {"success_rate": v["success_rate"], "sensitivity": v["sensitivity"]}
                                     for k, v in summary["references"].items()}}, indent=2))


if __name__ == "__main__":
    main()
