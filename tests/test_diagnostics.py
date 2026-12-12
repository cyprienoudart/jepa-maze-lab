import math

import numpy as np
import pytest
import torch

from jepa_maze_lab.data import CollectConfig, collect
from jepa_maze_lab.diagnostics import SensitivityConfig, action_sensitivity, alignment, play, random_actions, spread
from jepa_maze_lab.env import MAX_STEP, Layout
from jepa_maze_lab.model import ModelConfig, WorldModel
from jepa_maze_lab.train import Trainer, TrainConfig, train

TINY = ModelConfig(channels=(4, 8), blocks=1, embed_dim=16, idm_hidden=8)
SMALL = SensitivityConfig(n_states=16, n_actions=4, horizons=(1, 3))


@pytest.fixture(scope="module")
def traj():
    return collect(CollectConfig(n_transitions=20 * 60, length=21, seed=1))


class Oracle(torch.nn.Module):
    """Encodes a frame as the agent's position (centroid of the agent channel) and
    predicts by playing the actions in the arena: an exact predictor."""

    def __init__(self, layout: Layout) -> None:
        super().__init__()
        self.layout = layout

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        agent = obs[..., 0, :, :].float()
        idx = torch.arange(agent.shape[-1], dtype=torch.float32)
        mass = agent.sum(dim=(-1, -2))
        x = (agent.sum(dim=-2) * idx).sum(-1) / mass
        y = (agent.sum(dim=-1) * idx).sum(-1) / mass
        return torch.stack([x, y], dim=-1)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        reached = play(self.layout, z0.double().numpy(), actions.double().numpy())
        return torch.from_numpy(reached).float()


def test_spread_and_alignment_on_known_values():
    x = np.array([[[0.0, 0.0], [2.0, 0.0]], [[0.0, 0.0], [0.0, 4.0]]])  # (states, actions, 2)
    assert np.allclose(spread(x, axis=1), [1.0, 2.0])
    assert alignment(x, 3 * x, axis=1) == pytest.approx(1.0)
    assert alignment(x, -x, axis=1) == pytest.approx(-1.0)
    assert alignment(x, x[:, ::-1], axis=1) == pytest.approx(-1.0)
    assert math.isnan(alignment(np.zeros_like(x), x, axis=1))


def test_random_actions_follow_the_random_policy():
    a = random_actions(np.random.default_rng(0), (2000,))
    norm = np.linalg.norm(a, axis=-1)
    assert a.shape == (2000, 2) and a.dtype == np.float32
    assert norm.max() <= MAX_STEP + 1e-5 and abs(norm.mean() - MAX_STEP / 2) < 0.1


def test_a_predictor_that_ignores_the_action_scores_zero(traj):
    model = WorldModel(TINY)
    with torch.no_grad():
        for name, p in model.predictor.gru.named_parameters():
            if name.startswith("weight_ih"):
                p.zero_()
    out = action_sensitivity(model, traj, SMALL)
    for m in out["horizons"].values():
        assert m["pred_action_spread"] == pytest.approx(0.0, abs=1e-6)
        assert m["sensitivity"] == pytest.approx(0.0, abs=1e-5)
        assert math.isnan(m["alignment"])  # no variation, no direction
        assert m["true_action_spread"] > 0 and m["position_spread"] > 0
    assert out["state_spread"] > 0


def test_an_exact_predictor_scores_one(traj):
    out = action_sensitivity(Oracle(traj.layout), traj, SensitivityConfig(n_states=64, n_actions=8, horizons=(1, 4)))
    for m in out["horizons"].values():
        # Only the centroid of the rendered dot separates the oracle from the truth.
        assert m["sensitivity"] == pytest.approx(1.0, abs=0.02)
        assert m["alignment"] == pytest.approx(1.0, abs=0.01)
        # The oracle's latent space is the position itself.
        assert m["true_action_spread"] == pytest.approx(m["position_spread"], rel=0.05)


def test_sensitivity_is_deterministic(traj):
    model = WorldModel(TINY)
    assert action_sensitivity(model, traj, SMALL) == action_sensitivity(model, traj, SMALL)


def tiny_config(**kw) -> TrainConfig:
    base = dict(steps=6, batch_size=8, horizon=4, probe_frames=64, device="cpu", log_every=2, model=TINY)
    return TrainConfig(**{**base, **kw})


def test_a_resumed_run_equals_an_uninterrupted_one(traj, tmp_path):
    whole = train(tiny_config(), traj)
    first = Trainer(tiny_config(), traj)
    first.run(until=3)
    first.save(tmp_path / "state.pt")
    resumed = Trainer.load(tmp_path / "state.pt", traj)
    assert resumed.step == 3
    resumed.run()
    result = resumed.result()
    for (k, v1), v2 in zip(whole.model.state_dict().items(), result.model.state_dict().values(), strict=True):
        assert torch.equal(v1, v2), k
    untimed = lambda h: [{k: v for k, v in e.items() if k != "seconds"} for e in h]  # noqa: E731
    assert untimed(result.history) == untimed(whole.history)
    assert result.metrics["step"] == 6
    assert {k: v for k, v in result.metrics.items() if k != "train_seconds"} == {
        k: v for k, v in whole.metrics.items() if k != "train_seconds"
    }


def test_a_snapshot_does_not_disturb_training(traj):
    whole = train(tiny_config(), traj)
    trainer = Trainer(tiny_config(), traj)
    trainer.run(until=2)
    snap = trainer.result()
    assert snap.metrics["step"] == 2
    trainer.run()
    for v1, v2 in zip(whole.model.state_dict().values(), trainer.result().model.state_dict().values(), strict=True):
        assert torch.equal(v1, v2)


def test_run_refuses_to_go_backwards_or_past_the_schedule(traj):
    trainer = Trainer(tiny_config(), traj)
    trainer.run(until=4)
    with pytest.raises(ValueError):
        trainer.run(until=2)
    with pytest.raises(ValueError):
        trainer.run(until=7)
