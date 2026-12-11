"""Goal-conditioned offline RL baselines: GCBC and GCIQL, and a minimal success-rate evaluator.

PLDM (Sobal et al. 2025, section 4 and appendix J.1.1) compares planning in a learned
world model with model-free goal-conditioned offline RL trained on the same reward-free
data. This module implements the two simplest of those baselines, written from the
method descriptions (Ghosh et al. 2019 for GCBC; Kostrikov et al. 2021 and Park et al.
2024, OGBench, for GCIQL):

* **GCBC**: goal-conditioned behaviour cloning. A goal is a frame drawn uniformly from
  the future of the same trajectory (hindsight relabelling); the policy regresses the
  logged action.
* **GCIQL**: implicit Q-learning with goal-conditioned rewards. Reward is ``-1`` until
  the goal is reached (``0`` and episode end when the goal is the current frame);
  ``V`` is fitted to the target ``Q`` by expectile regression (0.7), ``Q`` to
  ``r + gamma V(s')``, and the policy is extracted by DDPG+BC (maximise ``Q``, with a
  behaviour-cloning term weighted by ``alpha``).

Every network sees the observation and the goal stacked along channels (early fusion)
through the same small convolutional encoder.

A policy is any function ``(obs, goal) -> action`` on batches: ``obs`` and ``goal`` are
uint8 frames (B, 2, H, W) as :meth:`Layout.render` makes them, the action is (B, 2) in
pixels. :func:`evaluate` runs such a policy from start/goal pairs; :func:`train` turns a
config and a dataset into a trained :class:`Agent` and its training curves, so later
tasks can retrain the baselines on other datasets.
"""

from __future__ import annotations

import copy
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from jepa_maze_lab.data import Trajectories
from jepa_maze_lab.env import MAX_STEP, Layout

Policy = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""``(obs uint8 (B, 2, H, W), goal uint8 (B, 2, H, W)) -> actions float (B, 2)``, in pixels."""

METHODS = ("gcbc", "gciql")
CHECKPOINT = "agent.pt"


# Configuration.


@dataclass(frozen=True)
class BaselineConfig:
    """Everything that defines a training run; equal configs and data give the same agent on CPU."""

    method: str = "gciql"
    steps: int = 6_000
    batch: int = 256
    lr: float = 3e-4
    hidden: int = 256
    seed: int = 0
    # GCIQL (appendix J.1.1 of PLDM; OGBench defaults otherwise).
    gamma: float = 0.99
    expectile: float = 0.7
    alpha: float = 0.3
    """Weight of the behaviour-cloning term in the DDPG+BC actor loss (PLDM: 0.3 or 0.003)."""
    tau: float = 0.005
    """Polyak rate of the target Q network."""
    value_p_curgoal: float = 0.2
    value_p_trajgoal: float = 0.5
    value_p_randomgoal: float = 0.3
    """Goal mix of the value loss: current frame, future of the same trajectory (geometric
    with ``gamma``), any frame of the dataset."""
    actor_p_randomgoal: float = 0.0
    """Share of actor goals drawn from the whole dataset instead of the same trajectory's
    future (PLDM: 0 or 0.3); also used by GCBC."""

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        mix = self.value_p_curgoal + self.value_p_trajgoal + self.value_p_randomgoal
        if not np.isclose(mix, 1.0):
            raise ValueError("value goal probabilities must sum to 1")
        if not 0.0 <= self.actor_p_randomgoal <= 1.0:
            raise ValueError("actor_p_randomgoal must be in [0, 1]")
        if not 0.5 <= self.expectile < 1.0:
            raise ValueError("expectile must be in [0.5, 1)")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class EvalConfig:
    """Start/goal pairs in opposite rooms, a step budget and a success radius, in pixels."""

    n_pairs: int = 200
    budget: int = 200
    success_radius: float = 3.0
    """An episode succeeds, and stops, once the agent is within this distance of the goal.
    Larger than ``MAX_STEP``, so a full step cannot jump over the disc."""
    seed: int = 1234

    def to_dict(self) -> dict:
        return asdict(self)


# Networks.


class Encoder(nn.Module):
    """Convolutional encoder of an observation and a goal stacked along channels, 64x64 input."""

    def __init__(self, in_channels: int = 4, out_dim: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, 8, stride=4, padding=2),  # 16x16
            nn.GELU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1),  # 8x8
            nn.GELU(),
            nn.Conv2d(32, 32, 4, stride=2, padding=1),  # 4x4
            nn.GELU(),
            nn.Flatten(),
        )
        self.proj = nn.Sequential(nn.Linear(32 * 4 * 4, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, obs: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return self.proj(self.conv(torch.cat([obs, goal], dim=1)))


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, out_dim)
    )


class Actor(nn.Module):
    """Deterministic goal-conditioned policy; output in ``[-1, 1]^2``, i.e. actions over ``MAX_STEP``."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.encoder = Encoder(out_dim=hidden)
        self.head = _mlp(hidden, hidden, 2)

    def forward(self, obs: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head(self.encoder(obs, goal)))


class Value(nn.Module):
    """``V(s, g)``, a scalar per pair."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.encoder = Encoder(out_dim=hidden)
        self.head = _mlp(hidden, hidden, 1)

    def forward(self, obs: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(obs, goal)).squeeze(-1)


class Critic(nn.Module):
    """Two ``Q(s, a, g)`` heads on a shared encoder; returns (2, B)."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.encoder = Encoder(out_dim=hidden)
        self.heads = nn.ModuleList([_mlp(hidden + 2, hidden, 1) for _ in range(2)])

    def forward(self, obs: torch.Tensor, action: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.encoder(obs, goal), action], dim=-1)
        return torch.stack([head(h).squeeze(-1) for head in self.heads])


def n_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


# Data: goal-conditioned batches with hindsight relabelling.


class GoalSampler:
    """Draws (frame, action, next frame, goal) batches from a :class:`Trajectories` set.

    Frames are indexed by (trajectory, time); the last frame of a trajectory has no action,
    so transitions start at times ``0 .. T-2``. Goals are rendered from stored positions.
    """

    def __init__(self, data: Trajectories, rng: np.random.Generator):
        self.data = data
        self.rng = rng
        self.n, self.t = data.positions.shape[:2]

    def _future(self, t: np.ndarray, geometric: float | None) -> np.ndarray:
        """A goal time in ``[t + 1, T - 1]``: uniform, or geometric with parameter ``1 - gamma``, capped."""
        last = self.t - 1
        if geometric is None:
            return self.rng.integers(t + 1, last + 1)
        offset = self.rng.geometric(1.0 - geometric, size=t.shape)
        return np.minimum(t + offset, last)

    def _goals(self, traj: np.ndarray, t: np.ndarray, p_cur: float, p_rand: float, geometric: float | None):
        """Goal (trajectory, time) per sample; ``p_cur`` current frame, ``p_rand`` any frame, else future."""
        b = len(traj)
        g_traj, g_t = traj.copy(), self._future(t, geometric)
        u = self.rng.random(b)
        cur = u < p_cur
        rand = (u >= p_cur) & (u < p_cur + p_rand)
        g_t[cur] = t[cur]
        g_traj[rand] = self.rng.integers(0, self.n, rand.sum())
        g_t[rand] = self.rng.integers(0, self.t, rand.sum())
        return g_traj, g_t

    def sample(self, batch: int, config: BaselineConfig) -> dict[str, np.ndarray]:
        traj = self.rng.integers(0, self.n, batch)
        t = self.rng.integers(0, self.t - 1, batch)
        pos = self.data.positions
        out = {"obs": pos[traj, t], "actions": self.data.actions[traj, t] / MAX_STEP}
        a_traj, a_t = self._goals(traj, t, 0.0, config.actor_p_randomgoal, None)
        out["actor_goal"] = pos[a_traj, a_t]
        if config.method == "gciql":
            out["next_obs"] = pos[traj, t + 1]
            v_traj, v_t = self._goals(traj, t, config.value_p_curgoal, config.value_p_randomgoal, config.gamma)
            out["value_goal"] = pos[v_traj, v_t]
            # The goal is reached when it is the current frame itself.
            out["success"] = ((v_traj == traj) & (v_t == t)).astype(np.float32)
        return out


FRAME_KEYS = ("obs", "next_obs", "actor_goal", "value_goal")
"""Batch entries holding positions, sent to the networks as rendered frames."""


def _to_device(layout: Layout, raw: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    """Render every position entry in one call, move it as uint8 and scale to [0, 1] on ``device``."""
    keys = [k for k in FRAME_KEYS if k in raw]
    frames = torch.from_numpy(layout.render(np.concatenate([raw[k] for k in keys])))
    frames = frames.to(device).float().div_(255.0).split([len(raw[k]) for k in keys])
    out = dict(zip(keys, frames, strict=True))
    for k, v in raw.items():
        if k not in FRAME_KEYS:
            out[k] = torch.from_numpy(np.asarray(v, dtype=np.float32)).to(device)
    return out


# Agent.


def default_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Agent:
    """A trained baseline: its networks, config and the layout it was trained on."""

    def __init__(self, config: BaselineConfig, layout: Layout, device: torch.device | str = "cpu"):
        self.config = config
        self.layout = layout
        self.device = torch.device(device)
        torch.manual_seed(config.seed)
        self.actor = Actor(config.hidden).to(self.device)
        self.value: Value | None = None
        self.critic: Critic | None = None
        self.target_critic: Critic | None = None
        if config.method == "gciql":
            self.value = Value(config.hidden).to(self.device)
            self.critic = Critic(config.hidden).to(self.device)
            self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)

    def modules(self) -> dict[str, nn.Module]:
        mods = {"actor": self.actor, "value": self.value, "critic": self.critic, "target_critic": self.target_critic}
        return {k: v for k, v in mods.items() if v is not None}

    @torch.no_grad()
    def act(self, obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """The policy: uint8 frames (B, 2, H, W) and goals (B, 2, H, W) -> actions (B, 2) in pixels."""
        self.actor.eval()
        o = torch.from_numpy(np.ascontiguousarray(obs)).to(self.device, torch.float32) / 255.0
        g = torch.from_numpy(np.ascontiguousarray(goal)).to(self.device, torch.float32) / 255.0
        return self.actor(o, g).cpu().numpy().astype(np.float64) * MAX_STEP

    def save(self, directory: Path) -> None:
        """Write ``agent.pt`` (weights, config, layout) through a temporary file and a rename."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        state = {
            "config": self.config.to_dict(),
            "layout": self.layout.to_dict(),
            "modules": {k: m.state_dict() for k, m in self.modules().items()},
        }
        tmp = directory / f".{CHECKPOINT}.tmp"
        torch.save(state, tmp)
        os.replace(tmp, directory / CHECKPOINT)

    @classmethod
    def load(cls, directory: Path, device: torch.device | str = "cpu") -> Agent:
        state = torch.load(Path(directory) / CHECKPOINT, map_location=device, weights_only=True)
        agent = cls(BaselineConfig(**state["config"]), Layout(**state["layout"]), device)
        for k, m in agent.modules().items():
            m.load_state_dict(state["modules"][k])
        return agent


def _expectile_loss(diff: torch.Tensor, expectile: float) -> torch.Tensor:
    weight = torch.where(diff > 0, expectile, 1.0 - expectile)
    return (weight * diff.pow(2)).mean()


def _gcbc_step(agent: Agent, batch: dict[str, torch.Tensor], opt: dict) -> dict[str, torch.Tensor]:
    pred = agent.actor(batch["obs"], batch["actor_goal"])
    loss = F.mse_loss(pred, batch["actions"])
    opt["actor"].zero_grad()
    loss.backward()
    opt["actor"].step()
    return {"actor_loss": loss.detach()}


def _gciql_step(agent: Agent, batch: dict[str, torch.Tensor], opt: dict) -> dict[str, torch.Tensor]:
    cfg = agent.config
    obs, next_obs, act, goal = batch["obs"], batch["next_obs"], batch["actions"], batch["value_goal"]
    reward = batch["success"] - 1.0
    mask = 1.0 - batch["success"]

    # V: expectile regression towards the smaller target Q.
    with torch.no_grad():
        q_target = agent.target_critic(obs, act, goal).min(dim=0).values
    v = agent.value(obs, goal)
    value_loss = _expectile_loss(q_target - v, cfg.expectile)
    opt["value"].zero_grad()
    value_loss.backward()
    opt["value"].step()

    # Q: one-step TD target through V.
    with torch.no_grad():
        target = reward + cfg.gamma * mask * agent.value(next_obs, goal)
    q = agent.critic(obs, act, goal)
    critic_loss = (q - target).pow(2).mean()
    opt["critic"].zero_grad()
    critic_loss.backward()
    opt["critic"].step()

    # Actor: DDPG+BC, Q normalised by its mean magnitude so alpha is scale-free.
    a_goal = batch["actor_goal"]
    pi = agent.actor(obs, a_goal)
    q_pi = agent.critic(obs, pi, a_goal).mean(dim=0)
    q_loss = -q_pi.mean() / q_pi.abs().mean().detach().clamp_min(1e-6)
    bc_loss = F.mse_loss(pi, act)
    actor_loss = q_loss + cfg.alpha * bc_loss
    opt["actor"].zero_grad()
    actor_loss.backward()
    opt["actor"].step()

    with torch.no_grad():
        for p, tp in zip(agent.critic.parameters(), agent.target_critic.parameters(), strict=True):
            tp.lerp_(p, cfg.tau)
    return {
        "value_loss": value_loss.detach(),
        "critic_loss": critic_loss.detach(),
        "actor_loss": actor_loss.detach(),
        "bc_loss": bc_loss.detach(),
        "v_mean": v.mean().detach(),
    }


@dataclass
class TrainResult:
    agent: Agent
    history: list[dict] = field(default_factory=list)
    seconds: float = 0.0


def train(
    config: BaselineConfig,
    data: Trajectories,
    device: torch.device | str | None = None,
    log_every: int = 500,
    log: Callable[[dict], None] | None = None,
) -> TrainResult:
    """Train one baseline on ``data``; deterministic given ``config`` and ``data`` on CPU."""
    device = default_device() if device is None else torch.device(device)
    agent = Agent(config, data.layout, device)
    sampler = GoalSampler(data, np.random.default_rng(config.seed))
    opt = {k: torch.optim.Adam(m.parameters(), lr=config.lr) for k, m in agent.modules().items() if k != "target_critic"}
    step_fn = _gcbc_step if config.method == "gcbc" else _gciql_step
    for m in agent.modules().values():
        m.train()

    result = TrainResult(agent)
    start = time.perf_counter()
    running: dict[str, torch.Tensor] = {}
    for step in range(1, config.steps + 1):
        batch = _to_device(data.layout, sampler.sample(config.batch, config), device)
        for k, v in step_fn(agent, batch, opt).items():
            running[k] = running[k] + v if k in running else v  # summed on the device, read at log time
        if step % log_every == 0 or step == config.steps:
            n = log_every if step % log_every == 0 else step % log_every
            row = {"step": step, **{k: v.item() / n for k, v in running.items()}, "seconds": time.perf_counter() - start}
            result.history.append(row)
            running = {}
            if log is not None:
                log(row)
    result.seconds = time.perf_counter() - start
    return result


# Evaluation.


def eval_pairs(layout: Layout, config: EvalConfig) -> tuple[np.ndarray, np.ndarray]:
    """Starts and goals (n_pairs, 2): half start left, half start right, goal in the other room."""
    rng = np.random.default_rng(config.seed)
    n_left = config.n_pairs // 2
    n_right = config.n_pairs - n_left
    starts = np.concatenate([layout.sample_free(rng, n_left, room=-1), layout.sample_free(rng, n_right, room=1)])
    goals = np.concatenate([layout.sample_free(rng, n_left, room=1), layout.sample_free(rng, n_right, room=-1)])
    return starts, goals


def evaluate(policy: Policy, layout: Layout, config: EvalConfig | None = None, return_paths: bool = False) -> dict:
    """Run ``policy`` from every start/goal pair for at most ``config.budget`` steps.

    All episodes advance together; an episode stops at its first step within
    ``success_radius`` of the goal. Returns the success rate, mean steps to success and
    final distances; with ``return_paths`` also the positions (n_pairs, budget + 1, 2).
    """
    config = config or EvalConfig()
    starts, goals = eval_pairs(layout, config)
    goal_frames = layout.render(goals)
    pos = starts.copy()
    done = np.linalg.norm(pos - goals, axis=-1) <= config.success_radius
    steps_to_success = np.where(done, 0, -1)
    paths = [pos.copy()]
    for step in range(1, config.budget + 1):
        if done.all():
            paths.extend([pos.copy()] * (config.budget + 1 - step))
            break
        active = ~done
        action = np.asarray(policy(layout.render(pos[active]), goal_frames[active]), dtype=np.float64)
        if action.shape != (active.sum(), 2):
            raise ValueError(f"policy returned shape {action.shape}, expected {(active.sum(), 2)}")
        pos[active] = layout.step(pos[active], action)
        reached = active & (np.linalg.norm(pos - goals, axis=-1) <= config.success_radius)
        steps_to_success[reached] = step
        done |= reached
        paths.append(pos.copy())
    final = np.linalg.norm(pos - goals, axis=-1)
    out = {
        "success_rate": float(done.mean()),
        "n_pairs": int(config.n_pairs),
        "mean_steps_success": float(steps_to_success[done].mean()) if done.any() else float("nan"),
        "mean_final_distance": float(final.mean()),
        "crossed_rate": float((layout.room(pos) == layout.room(goals)).mean()),
        "eval_config": config.to_dict(),
    }
    if return_paths:
        out["paths"] = np.stack(paths, axis=1)
    return out


def write_json(path: Path, obj: dict) -> None:
    """Write JSON through a temporary file and a rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)
