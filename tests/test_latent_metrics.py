import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_maze_lab.env import Layout
from jepa_maze_lab.latent_metrics import (
    ENCODER,
    H1Config,
    MapConfig,
    bootstrap_spearman,
    distance_agreement,
    geodesic,
    h1_measures,
    loo_r2,
    map_frames,
    map_measures,
    ranks,
    spearman,
)
from jepa_maze_lab.diagnostics import SensitivityConfig
from jepa_maze_lab.model import ModelConfig, WorldModel
from jepa_maze_lab.train import TrainConfig

SPEC = importlib.util.spec_from_file_location("map_vs_success", Path(__file__).parents[1] / "scripts" / "map_vs_success.py")
mvs = importlib.util.module_from_spec(SPEC)
sys.modules["map_vs_success"] = mvs  # dataclasses look their module up while it loads
SPEC.loader.exec_module(mvs)

TINY = ModelConfig(channels=(4, 8), blocks=1, embed_dim=16, idm_hidden=8)
SMALL = MapConfig(
    n_frames=128, start_transitions=20 * 30,
    sensitivity=SensitivityConfig(n_states=8, n_actions=4, horizons=(1, 4, 16)),
    h1=H1Config(ks=(5, 10), n_points=100, n_landmarks=60, shuffles=2),
)


def test_geodesic_goes_through_the_door():
    layout = Layout()
    a = np.array([[10.0, 40.0], [10.0, 40.0], [40.0, 30.0]])
    b = np.array([[20.0, 40.0], [54.0, 40.0], [50.0, 20.0]])
    door = np.array([layout.wall_x, layout.door_high - 0.5])
    expected_cross = np.linalg.norm(a[1] - door) + np.linalg.norm(door - b[1])
    d = geodesic(layout, a, b)
    assert d[0] == pytest.approx(10.0)
    assert d[1] == pytest.approx(expected_cross) and d[1] > 44.0
    assert d[2] == pytest.approx(np.hypot(10.0, 10.0))


def test_distance_agreement_rewards_geodesic_order_and_sees_the_wall():
    layout = Layout()
    rng = np.random.default_rng(0)
    left = layout.sample_free(rng, 500, room=-1)
    assert distance_agreement(left, left, layout) == pytest.approx(1.0)  # one room: euclid = geodesic
    both = layout.sample_free(rng, 500)
    assert distance_agreement(both, both, layout) < 0.9  # the raw position ignores the wall
    noise = rng.standard_normal((500, 8))
    assert abs(distance_agreement(noise, both, layout)) < 0.1
    assert abs(distance_agreement(noise, both, layout, max_geodesic=10.0)) < 0.1
    # Locally the wall rarely separates a pair, so raw positions order near pairs well.
    assert distance_agreement(both, both, layout, max_geodesic=10.0) > 0.9


def test_wall_gap_sees_the_wall_only_when_the_map_goes_around_it():
    layout = Layout()
    _, pos = map_frames(layout, 600, 0)
    # A map that is the geodesic itself agrees better with geodesic than with straight lines.
    geo_rank = distance_agreement(pos, pos, layout)
    euclid_rank = distance_agreement(pos, pos, layout, euclidean=True)
    assert euclid_rank == pytest.approx(1.0) and geo_rank < euclid_rank  # raw positions ignore the wall


def test_map_frames_cover_the_free_space_doorway_included():
    layout = Layout()
    obs, pos = map_frames(layout, 4000, 0)
    assert obs.shape == (4000, 2, 64, 64) and layout.is_free(pos).all()
    assert (layout.room(pos) == 0).sum() > 10  # the doorway is part of the map
    assert set(np.unique(layout.room(pos))) == {-1, 0, 1}


def test_h1_finds_a_ring_and_not_a_blob():
    rng = np.random.default_rng(0)
    angle = rng.uniform(0, 2 * np.pi, 300)
    ring = np.column_stack([np.cos(angle), np.sin(angle), 0.05 * rng.standard_normal((300, 6))])
    blob = rng.standard_normal((300, 2))
    cfg = H1Config(ks=(10,), n_points=300, n_landmarks=150, shuffles=3)
    r, b = h1_measures(ring, cfg), h1_measures(blob, cfg)
    assert r["h1_longest_k10"] > 3 * b["h1_longest_k10"]
    assert r["h1_ratio_k10"] > 3 and r["h1_significant_k10"] == 1.0
    assert h1_measures(ring, cfg) == r  # deterministic given the seed


def test_ranks_average_ties_and_spearman_matches_known_values():
    assert ranks(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [2.5, 0.0, 2.5, 1.0]
    x = np.arange(10.0)
    assert spearman(x, x**3) == pytest.approx(1.0)
    assert spearman(x, -np.exp(x)) == pytest.approx(-1.0)
    # Ties in the success rate (common: 0 % or 100 %) must not bias the correlation.
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], float)
    # Spearman = Pearson of the ranks; y's ties share rank 2 or 7, so it equals Pearson of x and y here.
    assert spearman(x, y) == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert np.isnan(spearman(x, np.ones(10)))


def test_bootstrap_interval_covers_the_estimate_and_narrows_with_more_models():
    rng = np.random.default_rng(0)

    def width(n):
        x = rng.standard_normal(n)
        y = x + rng.standard_normal(n)
        rho, lo, hi = bootstrap_spearman(x, y, n_boot=2000)
        assert lo <= rho <= hi
        return hi - lo

    assert width(400) < width(20)
    rho, lo, hi = bootstrap_spearman(np.arange(30.0), np.arange(30.0), n_boot=500)
    assert (rho, lo, hi) == pytest.approx((1.0, 1.0, 1.0))


def test_loo_r2_sees_a_predictive_measure_and_rejects_noise():
    rng = np.random.default_rng(1)
    signal = rng.uniform(0, 1, 40)
    success = 1 / (1 + np.exp(-12 * (signal - 0.5)))  # monotone, far from linear
    noise = rng.standard_normal(40)
    assert loo_r2(signal[:, None], success) > 0.8
    assert loo_r2(noise[:, None], success) < 0.1
    assert loo_r2(np.column_stack([signal, noise]), success) > 0.7


class Position(torch.nn.Module):
    """Encodes a frame as the agent's position and predicts no motion: a perfect map with
    a predictor that ignores the action (the failure of 3.6)."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        agent = obs[..., 0, :, :].float()
        idx = torch.arange(agent.shape[-1], dtype=torch.float32)
        mass = agent.sum(dim=(-1, -2))
        return torch.stack([(agent.sum(-2) * idx).sum(-1) / mass, (agent.sum(-1) * idx).sum(-1) / mass], -1)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return z0[:, None].expand(-1, actions.shape[1], -1)


def test_measures_separate_a_good_encoder_from_a_predictor_that_ignores_the_action():
    m = map_measures(Position(), [Layout()], SMALL)
    assert m["probe_r2"] > 0.99 and m["geodesic_local"] > 0.9  # the map is the position itself
    assert m["sensitivity_h1"] == pytest.approx(0.0) and m["sensitivity_h16"] == pytest.approx(0.0)
    assert len(m["per_layout"]) == 1


def test_measures_average_over_layouts_and_are_deterministic():
    model = WorldModel(TINY)
    lays = [Layout(), Layout(door_y=16, door_width=9)]
    a, b = map_measures(model, lays, SMALL), map_measures(model, lays, SMALL)
    assert a == b
    for k in ENCODER:
        assert a[k] == pytest.approx(np.mean([r[k] for r in a["per_layout"]]))


def _run(directory: Path) -> None:
    """A saved, untrained world model, as :func:`load_run` reads it."""
    directory.mkdir(parents=True)
    config = TrainConfig(model=TINY, device="cpu")
    torch.save({"config": config.to_dict(), "state_dict": WorldModel(TINY).state_dict(), "metrics": {}}, directory / "model.pt")


def _write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


@pytest.fixture
def fake_root(tmp_path):
    """A data folder with one model per source task, each with its success record."""
    succ = lambda s: {"success_rate": s, "success_rate_cross": s / 2, "success_rate_same_room": s}  # noqa: E731
    for i, s in enumerate((0.9, 0.3, 0.1)):
        _run(tmp_path / "runs" / "ablation" / f"v{i}-s0")
        _write(tmp_path / "eval" / "ablation" / f"v{i}-s0.json",
               {"seed": 0, "run": str(tmp_path / "runs" / "ablation" / f"v{i}-s0"), **succ(s)})
    _run(tmp_path / "runs" / "sweep" / "q-s1")
    _write(tmp_path / "eval" / "sweep" / "q-pldm-s1.json", {"seed": 1, "model": str(tmp_path / "runs/sweep/q-s1"), **succ(0.5)})
    _write(tmp_path / "eval" / "sweep" / "q-gciql-s1.json", {"seed": 1, **succ(0.5)})  # not a world model
    _run(tmp_path / "runs" / "stitching-T17-s0")
    _write(tmp_path / "eval" / "stitching" / "T17-pldm-s0.json",
           {"seed": 0, "model": {"path": str(tmp_path / "runs/stitching-T17-s0")}, **succ(0.7)})
    for step in (10000, 5000):
        _run(tmp_path / "runs" / "long" / f"step-{step}")
        _write(tmp_path / "eval" / "long" / f"step-{step}.json",
               {"seed": 0, "model": str(tmp_path / f"runs/long/step-{step}"), **succ(step / 12000)})
    for n in (1, 10):
        _run(tmp_path / "layouts" / "default" / "models" / f"pldm-n{n}-s0")
        _write(tmp_path / "layouts" / "default" / "cells" / f"pldm-n{n}-s0.json", {
            "seed": 0, "train_config": {"steps": 2000},
            "seen": {"success_rate": 0.8 / n, "per_layout": [{"layout": Layout(door_y=46, door_width=7).to_dict()}]},
            "unseen": {"success_rate": 0.2},
            "test_layouts": [Layout(door_y=16, door_width=9).to_dict()],
        })
    return tmp_path


def test_population_reads_every_pldm_model_with_its_measured_success(fake_root):
    models = mvs.population(fake_root)
    keys = [m.key for m in models]
    assert keys[:7] == ["ablation--v0-s0", "ablation--v1-s0", "ablation--v2-s0", "sweep--q-s1",
                        "stitching--T17-s0", "long--step-5000", "long--step-10000"]
    assert not any("gciql" in k for k in keys)
    main = [m for m in models if m.population == "main"]
    assert [m.success["success_rate"] for m in main][:3] == [0.9, 0.3, 0.1]
    seen = [m for m in models if m.population == "layouts-seen"]
    unseen = [m for m in models if m.population == "layouts-unseen"]
    assert len(seen) == len(unseen) == 2
    assert seen[0].layouts == (Layout(door_y=46, door_width=7),) and unseen[0].layouts == (Layout(door_y=16, door_width=9),)
    assert seen[1].success == {"success_rate": 0.08}


def test_end_to_end_measures_resume_and_summarise(fake_root):
    folder = fake_root / "eval" / "map"
    models = mvs.population(fake_root)
    records = [mvs.measure(m, folder, SMALL, torch.device("cpu")) for m in models]
    before = (folder / "models" / f"{models[0].key}.json").stat().st_mtime_ns
    again = mvs.measure(models[0], folder, SMALL, torch.device("cpu"))
    assert (folder / "models" / f"{models[0].key}.json").stat().st_mtime_ns == before  # reused, not re-measured
    assert again["measures"] == records[0]["measures"]
    summary = mvs.summarise(records, n_boot=200)
    main = summary["populations"]["main"]
    assert main["n"] == 7 and set(main["table"]) == set(mvs.MEASURES)
    assert set(main["loo_r2"]) == {"encoder", "predictor", "encoder+predictor"}
    assert main["best"] in mvs.MEASURES and len(main["misses"]) <= 8
    assert "layouts-seen" not in summary["populations"]  # two models: too few to correlate
    mvs.draw(records, summary, folder / "map_vs_success.png")
    assert (folder / "map_vs_success.png").exists()
