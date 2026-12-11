"""Train a goal-conditioned offline RL baseline (GCBC or GCIQL) and measure its success rate
on the planner's benchmark (:func:`jepa_maze_lab.plan.evaluate`, default :class:`EvalConfig`).

Reads a dataset from $JEPA_MAZE_LAB_DATA/datasets/<dataset>, writes the checkpoint,
the training curves and the evaluation to $JEPA_MAZE_LAB_DATA/baselines/<run>/, where
<run> is ``<dataset>-<method>-s<seed>`` unless --run is given. Several seeds run one
after the other; a summary over seeds goes to $JEPA_MAZE_LAB_DATA/baselines/<dataset>-<method>.json.

    uv run python scripts/train_baseline.py --method gciql --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import dataclasses
import subprocess

import numpy as np

from jepa_maze_lab import data_dir
from jepa_maze_lab.baselines import METHODS, Agent, BaselineConfig, train
from jepa_maze_lab.data import Trajectories
from jepa_maze_lab.plan import EvalConfig, evaluate, write_json


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    return out.stdout.strip() or "unknown"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--dataset", default="default")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--steps", type=int, default=BaselineConfig.steps)
    p.add_argument("--batch", type=int, default=BaselineConfig.batch)
    p.add_argument("--alpha", type=float, default=BaselineConfig.alpha)
    p.add_argument("--actor-p-randomgoal", type=float, default=BaselineConfig.actor_p_randomgoal)
    p.add_argument("--device", default=None, help="cpu or mps (default: mps if available)")
    p.add_argument("--run", default=None, help="run name prefix (default: <dataset>-<method>)")
    p.add_argument("--eval-only", action="store_true", help="evaluate existing checkpoints")
    args = p.parse_args()

    root = data_dir()
    data = Trajectories.load(root / "datasets" / args.dataset)
    prefix = args.run or f"{args.dataset}-{args.method}"
    eval_cfg = EvalConfig()
    commit = git_commit()
    rows = []
    for seed in args.seeds:
        cfg = BaselineConfig(
            method=args.method,
            steps=args.steps,
            batch=args.batch,
            alpha=args.alpha,
            actor_p_randomgoal=args.actor_p_randomgoal,
            seed=seed,
        )
        out = root / "baselines" / f"{prefix}-s{seed}"
        if args.eval_only:
            agent = Agent.load(out, device=args.device or "cpu")
            history, seconds = [], float("nan")
        else:
            result = train(cfg, data, device=args.device, log=lambda r, s=seed: print(f"[seed {s}]", _fmt(r), flush=True))
            agent, history, seconds = result.agent, result.history, result.seconds
            agent.save(out)
            write_json(out / "history.json", {"history": history})
        metrics = {k: v for k, v in evaluate(agent.act, data.layout, eval_cfg).items() if k != "paths"}
        row = {
            "seed": seed,
            "config": dataclasses.asdict(agent.config),
            "dataset": args.dataset,
            "train_seconds": seconds,
            "commit": commit,
            **metrics,
        }
        write_json(out / "eval.json", row)
        rows.append(row)
        print(
            f"[seed {seed}] success {metrics['success_rate']:.3f} (95 % CI {metrics['ci95'][0]:.3f}-{metrics['ci95'][1]:.3f}),"
            f" cross {metrics['success_rate_cross']:.3f}, same room {metrics['success_rate_same_room']:.3f},"
            f" final distance {metrics['mean_final_distance']:.2f}"
        )

    rates = np.array([r["success_rate"] for r in rows])
    summary = {
        "method": args.method,
        "dataset": args.dataset,
        "seeds": args.seeds,
        "success_rates": rates.tolist(),
        "success_mean": float(rates.mean()),
        "success_std": float(rates.std()),
        "success_rates_cross": [r["success_rate_cross"] for r in rows],
        "success_rates_same_room": [r["success_rate_same_room"] for r in rows],
        "commit": commit,
        "eval_config": eval_cfg.to_dict(),
    }
    write_json(root / "baselines" / f"{prefix}.json", summary)
    print(f"{args.method}: success {summary['success_mean']:.3f} +- {summary['success_std']:.3f} over seeds {args.seeds}")


def _fmt(row: dict) -> str:
    return ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items())


if __name__ == "__main__":
    main()
