import json

import numpy as np
import pytest
import torch

from jepa_maze_lab.data import CollectConfig, collect
from jepa_maze_lab.losses import LossWeights, cov_loss, pldm_loss, time_sim_loss, var_loss
from jepa_maze_lab.model import ModelConfig, WorldModel
from jepa_maze_lab.train import METRICS, TrainConfig, load_run, rankme, save_run, split, train

TINY = ModelConfig(channels=(4, 8), blocks=1, embed_dim=16, idm_hidden=8)


@pytest.fixture(scope="module")
def traj():
    return collect(CollectConfig(n_transitions=20 * 60, length=21, seed=1))


def tiny_config(**kw) -> TrainConfig:
    base = dict(steps=4, batch_size=8, horizon=4, probe_frames=64, device="cpu", log_every=2, model=TINY)
    return TrainConfig(**{**base, **kw})


def test_shapes_and_rollout():
    model = WorldModel(TINY)
    obs = torch.randint(0, 256, (3, 6, 2, 64, 64), dtype=torch.uint8)
    actions = torch.randn(3, 5, 2)
    z, pred = model(obs, actions)
    assert z.shape == (3, 6, 16)
    assert pred.shape == (3, 5, 16)
    assert model.inverse_dynamics(z[:, :-1], z[:, 1:]).shape == (3, 5, 2)


def test_rollout_is_causal_and_starts_from_z0():
    """Prediction k depends on actions 0..k only, and on the first encoding."""
    torch.manual_seed(0)
    model = WorldModel(TINY)
    z0 = torch.randn(2, 16)
    a = torch.randn(2, 5, 2)
    b = a.clone()
    b[:, 3:] += 1.0
    pa, pb = model.rollout(z0, a), model.rollout(z0, b)
    assert torch.allclose(pa[:, :3], pb[:, :3])
    assert not torch.allclose(pa[:, 3:], pb[:, 3:])
    assert not torch.allclose(model.rollout(z0 + 1.0, a)[:, 0], pa[:, 0])


def test_regularisers_on_known_inputs():
    collapsed = torch.zeros(32, 3, 8)
    assert var_loss(collapsed) == pytest.approx(1 - 1e-2, abs=1e-6)
    assert cov_loss(collapsed) == 0
    assert time_sim_loss(collapsed) == 0
    torch.manual_seed(0)
    spread = torch.randn(4096, 2, 8) * 2.0
    assert var_loss(spread) == 0
    assert cov_loss(spread) < 1e-2
    correlated = spread[..., :1].expand(-1, -1, 8)
    assert cov_loss(correlated) > 1.0


def test_zero_weights_leave_only_prediction():
    model = WorldModel(TINY)
    z, pred = torch.randn(4, 3, 16), torch.randn(4, 2, 16)
    total, terms = pldm_loss(model, z, pred, torch.zeros(4, 2, 2), LossWeights(alpha=0, beta=0, delta=0, omega=0))
    assert set(terms) == {"loss", "sim"}
    assert torch.equal(total, terms["sim"])
    _, terms = pldm_loss(model, z, pred, torch.zeros(4, 2, 2), LossWeights(omega=1.0))
    assert set(terms) == {"loss", "sim", "var", "cov", "time_sim", "idm"}


def test_first_only_regularises_the_first_encoding_alone():
    """Later encodings collapsed: penalised by default, ignored with regularise_first_only."""
    model = WorldModel(TINY)
    z = torch.cat([torch.randn(64, 1, 16), torch.zeros(64, 2, 16)], dim=1)
    pred = torch.zeros(64, 2, 16)
    _, every = pldm_loss(model, z, pred, torch.zeros(64, 2, 2), LossWeights())
    _, first = pldm_loss(model, z, pred, torch.zeros(64, 2, 2), LossWeights(regularise_first_only=True))
    assert first["var"] == pytest.approx(float(var_loss(z[:, :1])))
    assert first["cov"] == pytest.approx(float(cov_loss(z[:, :1])))
    assert every["var"] > first["var"] + 0.5


def test_rankme():
    rng = np.random.default_rng(0)
    assert rankme(np.ones((100, 8))) == pytest.approx(1.0, abs=1e-3)
    assert rankme(rng.standard_normal((5000, 8))) > 7.5


def test_split_is_disjoint_and_fixed(traj):
    a_train, a_held = split(traj, 0.2, seed=0)
    b_train, b_held = split(traj, 0.2, seed=0)
    assert len(a_held) == 12 and len(a_train) == 48
    np.testing.assert_array_equal(a_held.positions, b_held.positions)
    starts = {tuple(p) for p in a_train.positions[:, 0]}
    assert not starts & {tuple(p) for p in a_held.positions[:, 0]}


def test_training_is_deterministic(traj):
    r1, r2 = train(tiny_config(), traj), train(tiny_config(), traj)
    for (k, v1), v2 in zip(r1.model.state_dict().items(), r2.model.state_dict().values()):
        assert torch.equal(v1, v2), k
    untimed = lambda h: [{k: v for k, v in e.items() if k != "seconds"} for e in h]  # noqa: E731
    assert untimed(r1.history) == untimed(r2.history)
    r3 = train(tiny_config(seed=1), traj)
    assert not torch.equal(r1.model.state_dict()["encoder.fc.weight"], r3.model.state_dict()["encoder.fc.weight"])
    assert {"std", "rankme", "probe_r2", "pred_mse"} <= set(r1.metrics)


def test_save_and_load_round_trip(traj, tmp_path):
    config = tiny_config(loss=LossWeights(alpha=0.0, omega=0.5))
    result = train(config, traj)
    save_run(result, tmp_path)
    model, loaded, metrics = load_run(tmp_path)
    assert loaded == config
    assert metrics == result.metrics
    assert json.loads((tmp_path / METRICS).read_text())["config"]["loss"]["omega"] == 0.5
    obs = torch.randint(0, 256, (2, 2, 64, 64), dtype=torch.uint8)
    result.model.eval()
    assert torch.equal(model.encode(obs), result.model.encode(obs))
    emb = np.load(tmp_path / "embeddings.npz")
    assert emb["embeddings"].shape == (64, 16) and emb["positions"].shape == (64, 2)
