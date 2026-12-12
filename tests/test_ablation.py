import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_maze_lab.data import CollectConfig, collect
from jepa_maze_lab.env import Layout
from jepa_maze_lab.losses import LossWeights
from jepa_maze_lab.model import ModelConfig
from jepa_maze_lab.plan import EvalConfig, MPPIConfig
from jepa_maze_lab.train import TrainConfig

SPEC = importlib.util.spec_from_file_location("ablation", Path(__file__).parents[1] / "scripts" / "ablation.py")
ablation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ablation)

TERMS = ("alpha", "beta", "delta", "omega")


def changed(w: LossWeights) -> set[str]:
    full = asdict(ablation.FULL)
    return {k for k, v in asdict(w).items() if v != full[k]}


def test_full_is_the_pldm_objective():
    assert ablation.VARIANTS["full"] == LossWeights()


@pytest.mark.parametrize("variant,term", [("no-var", "alpha"), ("no-cov", "beta"), ("no-time", "delta")])
def test_each_ablation_drops_exactly_one_term(variant, term):
    w = ablation.VARIANTS[variant]
    assert changed(w) == {term} and getattr(w, term) == 0.0


def test_idm_adds_only_inverse_dynamics_and_pred_only_keeps_only_prediction():
    assert changed(ablation.VARIANTS["idm"]) == {"omega"} and ablation.VARIANTS["idm"].omega > 0
    assert all(getattr(ablation.VARIANTS["pred-only"], t) == 0.0 for t in TERMS)


def test_first_only_controls_change_only_where_the_regularisers_apply():
    assert changed(ablation.VARIANTS["full-first"]) == {"regularise_first_only"}
    assert changed(ablation.VARIANTS["no-time-first"]) == {"regularise_first_only", "delta"}


def test_every_variant_has_a_paper_entry():
    assert set(ablation.PAPER) == set(ablation.VARIANTS)


def record(variant: str, seed: int, successes: int, n: int = 10, std: float = 1.0) -> dict:
    return {
        "variant": variant, "seed": seed, "successes": successes, "n_pairs": n,
        "success_rate": successes / n, "success_rate_cross": 0.0, "success_rate_same_room": 1.0,
        "train_config": {"loss": asdict(ablation.VARIANTS[variant])},
        "train_metrics": {"std": std, "rankme": 10.0, "probe_r2": 0.9, "pred_mse": 0.1},
        "distance_agreement": 0.5, "local_agreement": 0.5,
    }


def test_aggregate_means_over_seeds_and_pools_the_interval():
    recs = [record("no-var", 1, 4), record("full", 0, 9), record("full", 1, 7), record("full", 2, 8, std=2.0)]
    s = ablation.aggregate(recs)
    assert list(s) == ["full", "no-var"]  # VARIANTS order, absent variants left out
    assert s["full"]["seeds"] == [0, 1, 2]
    assert s["full"]["mean"]["success_rate"] == pytest.approx(0.8)
    assert s["full"]["std"]["success_rate"] == pytest.approx(0.1)
    assert s["full"]["mean"]["std"] == pytest.approx(4 / 3)
    lo, hi = s["full"]["pooled_ci95"]
    assert lo < 0.8 < hi and hi - lo < 0.35  # 30 pooled trials, narrower than one seed's
    assert s["no-var"]["std"]["success_rate"] == 0.0
    assert s["full"]["paper"] == (0.980, 0.015)


def test_geodesic_goes_through_the_door():
    layout = Layout()
    a = np.array([[10.0, 40.0], [10.0, 40.0], [40.0, 30.0]])
    b = np.array([[20.0, 40.0], [54.0, 40.0], [50.0, 20.0]])
    door = np.array([layout.wall_x, layout.door_high - 0.5])
    expected_cross = np.linalg.norm(a[1] - door) + np.linalg.norm(door - b[1])
    d = ablation.geodesic(layout, a, b)
    assert d[0] == pytest.approx(10.0)
    assert d[1] == pytest.approx(expected_cross) and d[1] > 44.0
    assert d[2] == pytest.approx(np.hypot(10.0, 10.0))


def test_distance_agreement_rewards_geodesic_order_and_sees_the_wall():
    layout = Layout()
    rng = np.random.default_rng(0)
    left = layout.sample_free(rng, 500, room=-1)
    assert ablation.distance_agreement(left, left, layout) == pytest.approx(1.0)  # one room: euclid = geodesic
    both = layout.sample_free(rng, 500)
    assert ablation.distance_agreement(both, both, layout) < 0.9  # the raw position ignores the wall
    noise = rng.standard_normal((500, 8))
    assert abs(ablation.distance_agreement(noise, both, layout)) < 0.1
    assert abs(ablation.distance_agreement(noise, both, layout, max_geodesic=10.0)) < 0.1
    # Locally the wall rarely separates a pair, so raw positions order near pairs well.
    assert ablation.distance_agreement(both, both, layout, max_geodesic=10.0) > 0.9


@pytest.fixture(scope="module")
def traj():
    return collect(CollectConfig(n_transitions=20 * 60, length=21, seed=1))


def test_sweep_end_to_end_resumes_and_summarises(traj, tmp_path):
    base = TrainConfig(steps=2, batch_size=8, horizon=4, probe_frames=64, device="cpu", log_every=1,
                       model=ModelConfig(channels=(4, 8), blocks=1, embed_dim=16, idm_hidden=8))
    args = (base, traj, traj.layout, EvalConfig(n_pairs=4, budget=3), MPPIConfig(horizon=4, samples=8),
            tmp_path, "abl", torch.device("cpu"))
    for variant in ("full", "idm"):
        rec = ablation.run_cell(variant, 0, *args)
        assert rec["train_config"]["loss"] == asdict(ablation.VARIANTS[variant])
        assert {"std", "rankme", "probe_r2"} <= set(rec["train_metrics"])
        assert len(rec["pairs"]) == 4 and "paths" not in rec
    assert (tmp_path / "runs" / "abl" / "full-s0" / "model.pt").exists()

    # A finished cell is read back, not recomputed.
    path = tmp_path / "eval" / "abl" / "full-s0.json"
    stamp = path.stat().st_mtime_ns
    first = json.loads(path.read_text())
    assert ablation.run_cell("full", 0, *args) == first
    assert path.stat().st_mtime_ns == stamp

    # A saved model without its evaluation is reloaded, not retrained.
    path.unlink()
    model_stamp = (tmp_path / "runs" / "abl" / "full-s0" / "model.pt").stat().st_mtime_ns
    ablation.run_cell("full", 0, *args)
    assert (tmp_path / "runs" / "abl" / "full-s0" / "model.pt").stat().st_mtime_ns == model_stamp
    assert path.exists()

    summary = ablation.summarise(tmp_path, "abl", traj.layout)
    assert list(summary) == ["full", "idm"]
    assert -1.0 <= summary["full"]["mean"]["distance_agreement"] <= 1.0
    assert -1.0 <= summary["full"]["mean"]["local_agreement"] <= 1.0
    written = json.loads((tmp_path / "eval" / "abl" / "summary.json").read_text())
    assert set(written["variants"]) == {"full", "idm"}
    assert (tmp_path / "eval" / "abl" / "ablation.png").exists()
