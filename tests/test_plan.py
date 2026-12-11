import json

import numpy as np
import pytest
import torch

from jepa_maze_lab.env import MAX_STEP, Layout
from jepa_maze_lab.model import ModelConfig, WorldModel
from jepa_maze_lab.plan import (
    EvalConfig,
    MPPIConfig,
    MPPIPlanner,
    RandomPolicy,
    clip_norm,
    eval_pairs,
    evaluate,
    goal_distance,
    wilson_interval,
    write_json,
)

LAYOUT = Layout()


class PositionModel:
    """A perfect world model without walls: the embedding is the agent's position (the
    centroid of the agent channel) and the predictor adds the actions."""

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        agent = obs[:, 0].float()
        idx = torch.arange(agent.shape[-1], dtype=torch.float32)
        mass = agent.sum(dim=(1, 2))
        x = (agent.sum(dim=1) * idx).sum(dim=1) / mass
        y = (agent.sum(dim=2) * idx).sum(dim=1) / mass
        return torch.stack([x, y], dim=-1)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return z0[:, None] + actions.cumsum(dim=1)


def test_eval_pairs_split_and_determinism():
    cfg = EvalConfig(n_pairs=40, cross_fraction=0.5)
    starts, goals, cross = eval_pairs(LAYOUT, cfg)
    assert starts.shape == goals.shape == (40, 2) and cross.sum() == 20
    rooms_s, rooms_g = LAYOUT.room(starts), LAYOUT.room(goals)
    assert (rooms_s[cross] == -rooms_g[cross]).all()
    assert (rooms_s[~cross] == rooms_g[~cross]).all()
    assert (rooms_s[cross] == -1).sum() == 10 and (rooms_s[~cross] == -1).sum() == 10
    again = eval_pairs(LAYOUT, cfg)
    assert np.array_equal(starts, again[0]) and np.array_equal(goals, again[1])


def test_all_crossing_pairs_follow_the_baselines_draw():
    """cross_fraction=1 draws left starts, right starts, then their goals, from one rng."""
    starts, goals, cross = eval_pairs(LAYOUT, EvalConfig(n_pairs=6, cross_fraction=1.0, seed=3))
    rng = np.random.default_rng(3)
    expected_starts = np.concatenate([LAYOUT.sample_free(rng, 3, room=-1), LAYOUT.sample_free(rng, 3, room=1)])
    expected_goals = np.concatenate([LAYOUT.sample_free(rng, 3, room=1), LAYOUT.sample_free(rng, 3, room=-1)])
    assert cross.all()
    assert np.array_equal(starts, expected_starts) and np.array_equal(goals, expected_goals)


def test_wilson_interval():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3) and high == pytest.approx(0.5962, abs=1e-3)
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(10, 10)[1] == pytest.approx(1.0)
    # The bounds contain p exactly, even where rounding would push them past it.
    for n in (10, 50, 100, 150):
        assert wilson_interval(n, n)[1] == 1.0 and wilson_interval(0, n)[0] == 0.0
        for k in range(n + 1):
            low, high = wilson_interval(k, n)
            assert low <= k / n <= high


def test_clip_norm():
    a = torch.tensor([[3.0, 4.0], [0.3, 0.4]])
    out = clip_norm(a)
    assert torch.allclose(out[0], torch.tensor([0.6, 0.8])) and torch.allclose(out[1], a[1])


def test_oracle_policy_succeeds_and_json_is_complete(tmp_path):
    cfg = EvalConfig(n_pairs=8, cross_fraction=0.0, budget=60)
    starts, goals, _ = eval_pairs(LAYOUT, cfg)
    model = PositionModel()

    def oracle(obs, goal):
        here = model.encode(torch.from_numpy(obs)).numpy()
        there = model.encode(torch.from_numpy(goal)).numpy()
        return there - here  # clipped to MAX_STEP by the environment

    res = evaluate(oracle, LAYOUT, cfg)
    assert res["success_rate"] == 1.0 and res["ci95"][1] == 1.0
    assert res["paths"].shape == (8, 61, 2)
    assert all(p["success"] and p["steps"] <= 60 for p in res["pairs"])
    path = tmp_path / "out" / "oracle.json"
    write_json(path, {k: v for k, v in res.items() if k != "paths"})
    loaded = json.loads(path.read_text())
    assert loaded["n_pairs"] == 8 and len(loaded["pairs"]) == 8 and loaded["eval_config"]["budget"] == 60


def test_random_policy_is_a_floor():
    res = evaluate(RandomPolicy(0), LAYOUT, EvalConfig(n_pairs=20, budget=50))
    assert res["success_rate"] <= 0.2
    actions = RandomPolicy(1)(np.zeros((500, 2, 64, 64), np.uint8), None)
    assert (np.linalg.norm(actions, axis=-1) <= MAX_STEP + 1e-9).all()


def test_mppi_reaches_goals_with_a_perfect_model():
    planner = MPPIPlanner(PositionModel(), MPPIConfig(horizon=8, samples=64, seed=0))
    res = evaluate(planner, LAYOUT, EvalConfig(n_pairs=6, cross_fraction=0.0, budget=60))
    assert res["success_rate"] == 1.0


def test_mppi_with_an_inverted_cost_moves_away():
    """The cost is a parameter: its opposite makes the planner flee the target."""
    cfg = MPPIConfig(horizon=8, samples=64, seed=0)
    flee = MPPIPlanner(PositionModel(), cfg, cost=lambda pred, target: -goal_distance(pred, target))
    pos = np.array([[20.0, 30.0]])
    target = LAYOUT.render(np.array([[22.0, 30.0]]))
    flee.reset(1)
    start_dist = np.linalg.norm(pos - [22.0, 30.0])
    for _ in range(5):
        pos = LAYOUT.step(pos, flee(LAYOUT.render(pos), target))
    assert np.linalg.norm(pos - [22.0, 30.0]) > start_dist + 5


def test_mppi_actions_are_bounded_and_state_follows_episodes():
    model = WorldModel(ModelConfig(channels=(4, 8), blocks=1, embed_dim=16, idm_hidden=8)).eval()
    planner = MPPIPlanner(model, MPPIConfig(horizon=4, samples=16, chunk_steps=80))
    obs = LAYOUT.render(LAYOUT.sample_free(np.random.default_rng(0), 3))
    planner.reset(3)
    action = planner(obs, obs[::-1].copy())
    assert action.shape == (3, 2) and (np.linalg.norm(action, axis=-1) <= MAX_STEP + 1e-5).all()
    planner.keep(np.array([True, False, True]))
    assert planner(obs[[0, 2]], obs[[2, 0]]).shape == (2, 2)
    with pytest.raises(ValueError):
        planner(obs, obs)


def test_evaluate_keeps_a_stateful_policy_aligned():
    """keep() receives a mask over the episodes of the previous call."""
    calls = []

    class Recorder:
        def reset(self, n):
            self.n = n

        def keep(self, mask):
            assert len(mask) == self.n
            self.n = int(mask.sum())

        def __call__(self, obs, goal):
            assert len(obs) == self.n
            calls.append(len(obs))
            here = PositionModel().encode(torch.from_numpy(obs)).numpy()
            there = PositionModel().encode(torch.from_numpy(goal)).numpy()
            return there - here

    evaluate(Recorder(), LAYOUT, EvalConfig(n_pairs=6, cross_fraction=0.0, budget=60))
    assert calls[0] == 6 and calls[-1] < 6


def test_grouped_costs_match_one_pass():
    """The memory bound only splits the episodes into groups; costs are unchanged."""
    torch.manual_seed(0)
    model = WorldModel(ModelConfig(channels=(4, 8), blocks=1, embed_dim=16, idm_hidden=8)).eval()
    z0, target, actions = torch.randn(3, 16), torch.randn(3, 16), torch.rand(3, 10, 8, 2) - 0.5
    with torch.no_grad():
        whole = MPPIPlanner(model, MPPIConfig(horizon=8, samples=10))._costs(z0, actions, target)
        grouped = MPPIPlanner(model, MPPIConfig(horizon=8, samples=10, chunk_steps=80))._costs(z0, actions, target)
        direct = goal_distance(model.rollout(z0.repeat_interleave(10, 0), actions.reshape(30, 8, 2) * MAX_STEP)
                               .reshape(3, 10, 8, 16), target)
    assert whole.shape == (3, 10)
    assert torch.allclose(whole, grouped, atol=1e-6) and torch.allclose(whole, direct, atol=1e-6)
