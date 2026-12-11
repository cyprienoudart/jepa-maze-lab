"""Train a PLDM world model on an offline Two-Rooms dataset, measure it and save it.

Reads ``$JEPA_MAZE_LAB_DATA/datasets/<dataset>/`` and writes
``$JEPA_MAZE_LAB_DATA/runs/<name>/`` (model with its full config, measures, history,
held-out embeddings), then prints the measures as JSON.

    uv run python scripts/train.py --name pldm                 # PLDM Two-Rooms weights
    uv run python scripts/train.py --name collapsed --collapsed  # prediction loss only
    uv run python scripts/train.py --name no-var --alpha 0       # one ablation
"""

from __future__ import annotations

import argparse
import json

from jepa_maze_lab import data_dir
from jepa_maze_lab.data import Trajectories
from jepa_maze_lab.losses import LossWeights
from jepa_maze_lab.model import ModelConfig
from jepa_maze_lab.train import TrainConfig, save_run, train


def parse_args() -> argparse.Namespace:
    t, w, m = TrainConfig(), LossWeights(), ModelConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="run folder under $JEPA_MAZE_LAB_DATA/runs")
    p.add_argument("--dataset", default=t.dataset)
    p.add_argument("--steps", type=int, default=t.steps)
    p.add_argument("--batch-size", type=int, default=t.batch_size)
    p.add_argument("--horizon", type=int, default=t.horizon)
    p.add_argument("--lr", type=float, default=t.lr)
    p.add_argument("--seed", type=int, default=t.seed)
    p.add_argument("--device", default=t.device)
    p.add_argument("--embed-dim", type=int, default=m.embed_dim)
    p.add_argument("--gru-layers", type=int, default=m.gru_layers)
    p.add_argument("--alpha", type=float, default=w.alpha, help="variance weight")
    p.add_argument("--beta", type=float, default=w.beta, help="covariance weight")
    p.add_argument("--delta", type=float, default=w.delta, help="time-similarity weight")
    p.add_argument("--omega", type=float, default=w.omega, help="inverse dynamics weight")
    p.add_argument("--collapsed", action="store_true", help="set alpha, beta, delta and omega to 0")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    weights = LossWeights(alpha=a.alpha, beta=a.beta, delta=a.delta, omega=a.omega)
    if a.collapsed:
        weights = LossWeights(alpha=0.0, beta=0.0, delta=0.0, omega=0.0)
    config = TrainConfig(
        dataset=a.dataset, steps=a.steps, batch_size=a.batch_size, horizon=a.horizon, lr=a.lr,
        seed=a.seed, device=a.device, loss=weights,
        model=ModelConfig(embed_dim=a.embed_dim, gru_layers=a.gru_layers),
    )
    traj = Trajectories.load(data_dir() / "datasets" / config.dataset)
    result = train(config, traj, progress=lambda e: print(json.dumps(e), flush=True))
    out = data_dir() / "runs" / a.name
    save_run(result, out)
    print(json.dumps({**result.metrics, "path": str(out)}, indent=2))


if __name__ == "__main__":
    main()
