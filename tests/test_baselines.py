import numpy as np
import pytest
import torch

from jepa_maze_lab.baselines import (
    Actor,
    Agent,
    BaselineConfig,
    Critic,
    EvalConfig,
    GoalSampler,
    Value,
    _expectile_loss,
    eval_pairs,
    evaluate,
    train,
)
from jepa_maze_lab.data import CollectConfig, collect
from jepa_maze_lab.env import MAX_STEP, Layout
from jepa_maze_lab.model import Encoder


@pytest.fixture(scope="module")
def data():
    return collect(CollectConfig(n_transitions=600, length=31, seed=3))


def _oracle(layout: Layout):
    """A hand-written policy that reads positions back from the frames: go to the door, then to the goal."""
    door = np.array([layout.wall_x, layout.door_y], dtype=np.float64)

    def where(frames):
        agent = frames[:, 0].astype(np.float64)
        idx = np.arange(layout.size)
        w = agent.sum(axis=(1, 2))
        return np.stack([(agent.sum(axis=1) * idx).sum(1) / w, (agent.sum(axis=2) * idx).sum(1) / w], axis=-1)

    def policy(obs, goal):
        pos, g = where(obs), where(goal)
        room = layout.room(pos)
        same = room * layout.room(g) > 0
        aligned = (room == 0) | (np.abs(pos[:, 1] - door[1]) < 1.0)
        # Wrong room: reach the door row just before the wall, then cross horizontally.
        approach = np.c_[np.where(room < 0, layout.wall_left - 1.5, layout.wall_right + 1.5), np.full(len(pos), door[1])]
        cross = np.c_[g[:, 0], np.full(len(pos), door[1])]
        target = np.where(same[:, None], g, np.where(aligned[:, None], cross, approach))
        return target - pos

    return policy


def test_networks_shapes():
    obs = torch.randint(0, 256, (5, 2, 64, 64), dtype=torch.uint8)
    goal = torch.randint(0, 256, (5, 2, 64, 64), dtype=torch.uint8)
    a = Actor()(obs, goal)
    assert a.shape == (5, 2) and a.abs().max() <= 1.0
    assert Value()(obs, goal).shape == (5,)
    assert Critic()(obs, a, goal).shape == (2, 5)


def test_networks_share_the_world_model_encoder():
    for net in (Actor(), Value(), Critic()):
        assert isinstance(net.encoder.encoder, Encoder)


def test_sampler_hindsight_goals(data):
    cfg = BaselineConfig(method="gciql")
    s = GoalSampler(data, np.random.default_rng(0))
    b = s.sample(512, cfg)
    assert b["obs"].shape == (512, 2) and b["actions"].shape == (512, 2)
    assert np.abs(b["actions"]).max() <= 1.0 + 1e-6
    # Success marks goals drawn as the current frame (so equal to it); about value_p_curgoal of the batch.
    cur = np.all(b["value_goal"] == b["obs"], axis=-1)
    assert np.all(cur[b["success"].astype(bool)])
    assert 0.1 < b["success"].mean() < 0.3
    # With no random goals, the actor goal is a later frame of the same trajectory.
    pos = data.positions
    for o, g in zip(b["obs"][:50], b["actor_goal"][:50], strict=True):
        i, t = np.argwhere(np.all(pos == o, axis=-1))[0]
        later = pos[i, t + 1 :]
        assert np.any(np.all(later == g, axis=-1))


def test_expectile_loss_is_asymmetric():
    up, down = torch.tensor([1.0]), torch.tensor([-1.0])
    assert _expectile_loss(up, 0.7).item() == pytest.approx(0.7)
    assert _expectile_loss(down, 0.7).item() == pytest.approx(0.3)


def test_config_validation():
    with pytest.raises(ValueError):
        BaselineConfig(method="hiql")
    with pytest.raises(ValueError):
        BaselineConfig(value_p_curgoal=0.5)


@pytest.mark.parametrize("method", ["gcbc", "gciql"])
def test_train_is_deterministic_and_loss_drops(data, method):
    cfg = BaselineConfig(method=method, steps=30, batch=16, hidden=32, seed=1)
    r1 = train(cfg, data, device="cpu", log_every=10)
    r2 = train(cfg, data, device="cpu", log_every=10)
    assert [h["actor_loss"] for h in r1.history] == [h["actor_loss"] for h in r2.history]
    for p1, p2 in zip(r1.agent.actor.parameters(), r2.agent.actor.parameters(), strict=True):
        assert torch.equal(p1, p2)
    if method == "gciql":
        assert r1.history[-1]["critic_loss"] < r1.history[0]["critic_loss"]
    init = Agent(cfg, data.layout).actor
    assert any(not torch.equal(p, q) for p, q in zip(r1.agent.actor.parameters(), init.parameters(), strict=True))


def test_agent_policy_interface_and_checkpoint(data, tmp_path):
    cfg = BaselineConfig(method="gciql", steps=2, batch=8, hidden=32)
    agent = train(cfg, data, device="cpu", log_every=1).agent
    obs = data.layout.render(data.positions[:4, 0])
    goal = data.layout.render(data.positions[:4, -1])
    act = agent.act(obs, goal)
    assert act.shape == (4, 2) and np.abs(act).max() <= MAX_STEP + 1e-6
    agent.save(tmp_path)
    again = Agent.load(tmp_path)
    assert again.config == cfg
    np.testing.assert_allclose(again.act(obs, goal), act, rtol=1e-6, atol=1e-6)


def test_eval_pairs_are_in_opposite_rooms_and_reproducible():
    layout = Layout()
    cfg = EvalConfig(n_pairs=20, seed=7)
    s1, g1 = eval_pairs(layout, cfg)
    s2, g2 = eval_pairs(layout, cfg)
    assert np.array_equal(s1, s2) and np.array_equal(g1, g2)
    assert np.all(layout.room(s1) == -layout.room(g1))


def test_evaluate_scores_an_oracle_and_a_still_policy():
    layout = Layout()
    cfg = EvalConfig(n_pairs=20, budget=200)
    good = evaluate(_oracle(layout), layout, cfg, return_paths=True)
    assert good["success_rate"] == 1.0
    assert good["paths"].shape == (20, 201, 2)
    still = evaluate(lambda o, g: np.zeros((len(o), 2)), layout, cfg)
    assert still["success_rate"] == 0.0


def test_evaluate_rejects_bad_action_shape():
    layout = Layout()
    with pytest.raises(ValueError):
        evaluate(lambda o, g: np.zeros((len(o), 3)), layout, EvalConfig(n_pairs=4, budget=2))
