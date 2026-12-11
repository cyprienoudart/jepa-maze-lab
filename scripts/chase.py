"""Flee a pursuer with the goal-reaching world model, no retraining (PLDM, section 4.6).

For every pursuer ``--speed`` (pixels per step) and every ``--seed`` (start positions,
planner and random-policy seed), runs the chase task of :mod:`jepa_maze_lab.chase` with:
the latent MPPI planner of every ``--run`` (a world model under
``$JEPA_MAZE_LAB_DATA/runs/<run>/``) with its cost flipped (:func:`flee_cost`), and the
baselines (random policy, straight-line flight, no action). Writes one JSON per variant,
speed and seed to ``$JEPA_MAZE_LAB_DATA/eval/<out>/<variant>-v<speed>-s<seed>.json``,
a ``summary.json`` with the survival rate per variant and speed over all seeds, and with
``--figure`` the survival curve ``survival.png`` and a few chases ``chases.png``.

    uv run python scripts/chase.py --run pldm --speed 0.25 --speed 0.5 --speed 0.75 --speed 1.0 \\
        --seed 0 --seed 1 --seed 2 --horizon 16 --figure
    uv run python scripts/chase.py --run pldm --episodes 10 --steps 20 --out chase-smoke
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from evaluate import commit, dataset_layout  # noqa: E402  (scripts/ is on sys.path)

from jepa_maze_lab import data_dir  # noqa: E402
from jepa_maze_lab.chase import ChaseConfig, StayPut, StraightFlee, chase, flee_cost  # noqa: E402
from jepa_maze_lab.env import Layout  # noqa: E402
from jepa_maze_lab.plan import MPPIConfig, MPPIPlanner, RandomPolicy, wilson_interval, write_json  # noqa: E402
from jepa_maze_lab.train import load_run, resolve_device  # noqa: E402

BASELINES = ("random", "straight", "still")


def parse_args() -> argparse.Namespace:
    c, m = ChaseConfig(), MPPIConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", default=[], help="world model under $JEPA_MAZE_LAB_DATA/runs (repeatable)")
    p.add_argument("--speed", action="append", type=float, help="pursuer speed, px per step (repeatable; default 1.0)")
    p.add_argument("--seed", action="append", type=int, help="episode and planner seed (repeatable; default 0)")
    p.add_argument("--no-baselines", action="store_true", help="skip the random, straight and still policies")
    p.add_argument("--out", default="chase", help="output folder under $JEPA_MAZE_LAB_DATA/eval")
    p.add_argument("--figure", action="store_true", help="draw the survival curve and a few chases")
    p.add_argument("--device", default="auto")
    p.add_argument("--episodes", type=int, default=c.n_episodes)
    p.add_argument("--steps", type=int, default=c.steps)
    p.add_argument("--radius", type=float, default=c.capture_radius)
    p.add_argument("--min-start-distance", type=float, default=c.min_start_distance)
    p.add_argument("--horizon", type=int, default=m.horizon)
    p.add_argument("--samples", type=int, default=m.samples)
    p.add_argument("--noise-std", type=float, default=m.noise_std)
    p.add_argument("--temperature", type=float, default=m.temperature)
    a = p.parse_args()
    a.speed = a.speed or [c.speed]
    a.seed = a.seed or [c.seed]
    if not a.run and a.no_baselines:
        p.error("nothing to evaluate: give a --run or keep the baselines")
    return a


def draw_survival(summary: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for name, rows in summary.items():
        speeds = [r["speed"] for r in rows]
        rate = np.array([r["survival_rate"] for r in rows])
        ci = np.array([r["ci95"] for r in rows])
        ax.errorbar(speeds, rate, yerr=[rate - ci[:, 0], ci[:, 1] - rate], marker="o", capsize=3, label=name)
    ax.set_xlabel("pursuer speed (px / step; agent max 2.45)")
    ax.set_ylabel("survival rate over 100 steps")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8)
    ax.set_title("Flee a pursuer, no retraining (95 % Wilson intervals)", fontsize=9)
    save(fig, path)


def draw_chases(results: dict[str, dict], layout: Layout, path: Path, shown: int = 4) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 4.4), squeeze=False)
    for ax, (name, res) in zip(axes[0], results.items()):
        ax.imshow(layout.wall_image(), cmap="Greys", origin="upper", vmin=0, vmax=400)
        for i in range(min(shown, res["n_episodes"])):
            ep, colour = res["episodes"][i], plt.cm.tab10(i % 10)
            end = ep["caught_at"] or res["chase_config"]["steps"]
            a, p = res["agent_paths"][i, : end + 1], res["pursuer_paths"][i, : end + 1]
            ax.plot(a[:, 0], a[:, 1], "-", lw=1.2, color=colour)
            ax.plot(p[:, 0], p[:, 1], ":", lw=1.0, color=colour)
            ax.plot(*a[0], "o", ms=5, color=colour)
            ax.plot(*p[0], "x", ms=6, color=colour)
            ax.plot(*a[-1], "s" if ep["survived"] else "X", ms=6, color=colour, mec="black", mew=0.5)
        ax.set_title(f"{name}: {res['survival_rate']:.0%} survive", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Agent (solid, o start) and pursuer (dotted, x start); X caught, square survived", fontsize=9)
    save(fig, path)


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    fig.savefig(tmp, dpi=130)
    plt.close(fig)
    tmp.replace(path)


def main() -> None:
    a = parse_args()
    device = resolve_device(a.device)
    out_dir = data_dir() / "eval" / a.out
    models = {run: load_run(data_dir() / "runs" / run, device=str(device)) for run in a.run}
    layouts = {dataset_layout(cfg.dataset) for _, cfg, _ in models.values()}
    if len(layouts) > 1:
        raise SystemExit("the runs were trained on different layouts: evaluate them separately")
    layout = layouts.pop() if layouts else Layout()
    variants = list(a.run) + ([] if a.no_baselines else list(BASELINES))
    pooled: dict[str, dict[float, list[int]]] = {v: {s: [0, 0, 0] for s in a.speed} for v in variants}
    figure_runs: dict[str, dict] = {}
    for speed in a.speed:
        for seed in a.seed:
            cfg = ChaseConfig(
                n_episodes=a.episodes, steps=a.steps, capture_radius=a.radius, speed=speed,
                min_start_distance=a.min_start_distance, seed=seed,
            )
            for name in variants:
                start = time.perf_counter()
                if name in models:
                    model, train_cfg, _ = models[name]
                    mppi = MPPIConfig(horizon=a.horizon, samples=a.samples, noise_std=a.noise_std,
                                      temperature=a.temperature, seed=seed)
                    policy = MPPIPlanner(model, mppi, cost=flee_cost, device=device)
                    planner = {"type": "mppi", **mppi.to_dict(), "cost": "flee_cost"}
                    model_info = {"run": name, "path": str(data_dir() / "runs" / name),
                                  "train_config": train_cfg.to_dict()}
                else:
                    policy = {"random": lambda: RandomPolicy(seed), "straight": StraightFlee, "still": StayPut}[name]()
                    planner, model_info = {"type": name, "seed": seed}, None
                res = chase(policy, layout, cfg)
                res["seconds"] = round(time.perf_counter() - start, 1)
                record = {
                    "variant": name, "model": model_info, "planner": planner, "layout": layout.to_dict(),
                    "device": str(device), "commit": commit(),
                    **{k: v for k, v in res.items() if not k.endswith("_paths")},
                }
                write_json(out_dir / f"{name}-v{speed:g}-s{seed}.json", record)
                acc = pooled[name][speed]
                acc[0] += res["survivors"]
                acc[1] += res["n_episodes"]
                acc[2] += res["mean_steps_survived"] * res["n_episodes"]
                print(json.dumps({"variant": name, "speed": speed, "seed": seed, "survival_rate": res["survival_rate"],
                                  "mean_steps_survived": res["mean_steps_survived"], "seconds": res["seconds"]}),
                      flush=True)
                if seed == a.seed[0] and speed == a.speed[len(a.speed) // 2]:
                    figure_runs[name] = res
    summary = {
        name: [
            {"speed": s, "survival_rate": k / n, "ci95": list(wilson_interval(k, n)), "survivors": k, "episodes": n,
             "mean_steps_survived": steps / n}
            for s, (k, n, steps) in by_speed.items()
        ]
        for name, by_speed in pooled.items()
    }
    write_json(out_dir / "summary.json", {"seeds": a.seed, "commit": commit(), "survival": summary})
    if a.figure:
        draw_survival(summary, out_dir / "survival.png")
        draw_chases(figure_runs, layout, out_dir / "chases.png")
    print(json.dumps({"out": str(out_dir), "survival": summary}, indent=2))


if __name__ == "__main__":
    main()
