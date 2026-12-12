"""Train, measure, save and reload a PLDM world model.

The entry point is :func:`train`: it takes a :class:`TrainConfig` and a dataset, and
returns the model with its measures. :func:`save_run` writes a run directory
(``model.pt`` with the full configuration, ``metrics.json``, ``history.json``,
``embeddings.npz``) and :func:`load_run` rebuilds the model from it, so later tasks
(planning, ablations, sweeps) reload a model without knowing how it was built.

Measures, all on trajectories held out from training:

- ``std``: mean over dimensions of the standard deviation of the embeddings (collapse
  shows as a value near 0);
- ``rankme``: effective rank of the embedding matrix (Garrido et al. 2023);
- ``probe_r2``: R^2 of a linear probe from embedding to agent position, fitted on frames
  of the training trajectories and scored on the held-out ones;
- ``pred_mse``: the prediction loss ``L_sim`` over the full horizon.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from jepa_maze_lab.data import Trajectories
from jepa_maze_lab.losses import LossWeights, pldm_loss
from jepa_maze_lab.model import ModelConfig, WorldModel

MODEL = "model.pt"
METRICS = "metrics.json"
HISTORY = "history.json"
EMBEDDINGS = "embeddings.npz"


@dataclass(frozen=True)
class TrainConfig:
    """Everything that defines a training run; saved with the model."""

    dataset: str = "default"
    """Dataset folder under ``$JEPA_MAZE_LAB_DATA/datasets`` (recorded, not read here)."""
    steps: int = 2000
    batch_size: int = 64
    horizon: int = 16
    """Predicted steps per training sequence (H); sequences have H + 1 frames."""
    lr: float = 7e-4
    seed: int = 0
    holdout_fraction: float = 0.05
    """Share of trajectories kept out of training, for every measure."""
    split_seed: int = 0
    """Seed of the train / held-out split, separate from ``seed`` so runs share it."""
    probe_frames: int = 8192
    """Frames used to fit the probe, and again (from held-out trajectories) to score it."""
    device: str = "auto"
    """``auto`` picks MPS, then CUDA, then CPU."""
    log_every: int = 100
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossWeights = field(default_factory=LossWeights)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> TrainConfig:
        return cls(**{**d, "model": ModelConfig.from_dict(d["model"]), "loss": LossWeights(**d["loss"])})


@dataclass
class TrainResult:
    model: WorldModel
    config: TrainConfig
    metrics: dict
    history: list[dict]
    held: Trajectories
    """The held-out trajectories the measures were taken on (not saved)."""


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def split(traj: Trajectories, fraction: float, seed: int) -> tuple[Trajectories, Trajectories]:
    """Trajectory-level split into (train, held-out); held-out has ``ceil(fraction * N)``."""
    n = len(traj)
    order = np.random.default_rng(seed).permutation(n)
    k = max(1, math.ceil(fraction * n))
    if k >= n:
        raise ValueError("holdout_fraction leaves no training trajectory")

    return traj.subset(np.sort(order[k:])), traj.subset(np.sort(order[:k]))


def _to_device(batch: dict[str, np.ndarray], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    obs = torch.from_numpy(batch["obs"]).to(device)
    actions = torch.from_numpy(batch["actions"]).to(device)
    return obs, actions


class Trainer:
    """A training run that can stop and resume: :meth:`run` advances it to a given step,
    :meth:`save` / :meth:`load` write and restore everything it depends on (weights,
    optimiser, learning-rate schedule, the batch sampler's random state, the history).

    The schedule always spans ``config.steps``, so a run stopped at any step and resumed
    gives the same weights as one that never stopped (exactly on CPU)."""

    def __init__(self, config: TrainConfig, traj: Trajectories) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        torch.manual_seed(config.seed)
        self.rng = np.random.default_rng(config.seed)
        self.train_traj, self.held = split(traj, config.holdout_fraction, config.split_seed)
        self.model = WorldModel(config.model).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=config.lr)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=config.steps)
        self.step = 0
        self.history: list[dict] = []
        self.seconds = 0.0
        """Training time spent so far, over every session of the run."""

    def run(self, until: int | None = None, progress: Callable[[dict], None] | None = None) -> None:
        """Train from the current step up to ``until`` (default and maximum:
        ``config.steps``). ``progress`` receives every logged history entry."""
        until = self.config.steps if until is None else until
        if not self.step <= until <= self.config.steps:
            raise ValueError(f"cannot run from step {self.step} to {until} (schedule of {self.config.steps})")
        config, model = self.config, self.model
        start = time.perf_counter() - self.seconds
        model.train()
        while self.step < until:
            self.step += 1
            batch = self.train_traj.sample(self.rng, config.batch_size, config.horizon + 1)
            obs, actions = _to_device(batch, self.device)
            z, pred = model(obs, actions)
            loss, terms = pldm_loss(model, z, pred, actions, config.loss)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            self.sched.step()
            if self.step % config.log_every == 0 or self.step == config.steps:
                entry = {"step": self.step, "seconds": round(time.perf_counter() - start, 1)}
                entry |= {k: float(v) for k, v in terms.items()}
                entry["batch_std"] = float(z.detach().std(dim=0).mean())
                self.history.append(entry)
                if progress:
                    progress(entry)
        self.seconds = time.perf_counter() - start

    def result(self) -> TrainResult:
        """Measure the model at the current step; the model is copied to the CPU, so
        training can go on afterwards."""
        metrics = evaluate(self.model, self.config, self.train_traj, self.held)
        self.model.train()
        metrics["train_seconds"] = round(self.seconds, 1)
        metrics["device"] = str(self.device)
        metrics["step"] = self.step
        model = WorldModel(self.config.model)
        model.load_state_dict({k: v.cpu() for k, v in self.model.state_dict().items()})
        return TrainResult(model, self.config, metrics, list(self.history), self.held)

    def state_dict(self) -> dict:
        return {
            "config": self.config.to_dict(),
            "step": self.step,
            "seconds": self.seconds,
            "history": self.history,
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
        }

    def save(self, path: Path) -> None:
        """Write the full training state to ``path`` (temporary file, then rename)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write(path, lambda p: torch.save(self.state_dict(), p))

    @classmethod
    def load(cls, path: Path, traj: Trajectories) -> Trainer:
        """Resume a run saved by :meth:`save`, on the same dataset."""
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        config = TrainConfig.from_dict(state["config"])
        trainer = cls(config, traj)
        trainer.model.load_state_dict(state["model"])
        trainer.opt.load_state_dict(state["opt"])
        trainer.sched.load_state_dict(state["sched"])
        trainer.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        trainer.step, trainer.seconds, trainer.history = state["step"], state["seconds"], state["history"]
        return trainer


def train(
    config: TrainConfig,
    traj: Trajectories,
    progress: Callable[[dict], None] | None = None,
) -> TrainResult:
    """Train a world model on ``traj`` and measure it on its held-out trajectories.

    Deterministic on CPU given the config and the dataset. ``progress`` receives every
    logged history entry. :class:`Trainer` does the same in resumable pieces.
    """
    trainer = Trainer(config, traj)
    trainer.run(progress=progress)
    return trainer.result()


@torch.no_grad()
def embed(model: WorldModel, obs: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Embeddings (N, D) float32 of observations uint8 (N, C, H, W)."""
    device = next(model.parameters()).device
    model.eval()
    out = [model.encode(torch.from_numpy(obs[i : i + chunk]).to(device)).cpu() for i in range(0, len(obs), chunk)]
    return torch.cat(out).numpy()


def rankme(z: np.ndarray, eps: float = 1e-7) -> float:
    """Effective rank: exp of the entropy of the normalised singular values of ``z`` (N, D)."""
    s = np.linalg.svd(z.astype(np.float64), compute_uv=False)
    p = s / s.sum() + eps
    return float(np.exp(-(p * np.log(p)).sum()))


def probe_r2(z_fit: np.ndarray, pos_fit: np.ndarray, z_test: np.ndarray, pos_test: np.ndarray) -> float:
    """R^2 on ``(z_test, pos_test)`` of a linear position probe fitted on ``(z_fit, pos_fit)``."""
    probe = Ridge(alpha=1e-3).fit(z_fit, pos_fit)
    return float(r2_score(pos_test, probe.predict(z_test)))


def frames(traj: Trajectories, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` random frames of ``traj``: observations uint8 (n, C, H, W) and positions (n, 2)."""
    b = traj.sample(np.random.default_rng(seed), n, 1)
    return b["obs"][:, 0], b["positions"][:, 0]


@torch.no_grad()
def evaluate(model: WorldModel, config: TrainConfig, train_traj: Trajectories, held: Trajectories) -> dict:
    """The measures of the module docstring; the model stays on its device."""
    fit_obs, fit_pos = frames(train_traj, config.probe_frames, config.split_seed + 1)
    test_obs, test_pos = frames(held, config.probe_frames, config.split_seed + 2)
    z_fit, z_test = embed(model, fit_obs), embed(model, test_obs)

    device = next(model.parameters()).device
    seq = held.sample(np.random.default_rng(config.split_seed + 3), 512, config.horizon + 1)
    obs, actions = _to_device(seq, device)
    z, pred = model(obs, actions)

    return {
        "std": float(z_test.std(axis=0).mean()),
        "rankme": rankme(z_test),
        "probe_r2": probe_r2(z_fit, fit_pos, z_test, test_pos),
        "pred_mse": float((pred - z[:, 1:]).pow(2).mean()),
        "embed_dim": int(z_test.shape[1]),
        "held_out_trajectories": len(held),
    }


def _write(path: Path, write: Callable[[Path], None]) -> None:
    """Write through a temporary file in the same directory, then rename."""
    tmp = path.with_name(f".{path.name}.tmp{path.suffix}")
    write(tmp)
    os.replace(tmp, path)


def save_run(result: TrainResult, directory: Path) -> None:
    """Write the run directory, held-out embeddings and their positions included."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"config": result.config.to_dict(), "state_dict": result.model.state_dict(), "metrics": result.metrics}
    _write(directory / MODEL, lambda p: torch.save(payload, p))
    for name, obj in ((METRICS, {"config": result.config.to_dict(), **result.metrics}), (HISTORY, result.history)):
        _write(directory / name, lambda p, obj=obj: p.write_text(json.dumps(obj, indent=2) + "\n"))
    obs, pos = frames(result.held, result.config.probe_frames, result.config.split_seed + 2)
    z = embed(result.model, obs)
    _write(directory / EMBEDDINGS, lambda p: np.savez(p, embeddings=z, positions=pos))


def load_run(directory: Path, device: str = "cpu") -> tuple[WorldModel, TrainConfig, dict]:
    """Rebuild a saved model (in eval mode), with its training config and measures."""
    payload = torch.load(Path(directory) / MODEL, map_location=device, weights_only=True)
    config = TrainConfig.from_dict(payload["config"])
    model = WorldModel(config.model)
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), config, payload["metrics"]
