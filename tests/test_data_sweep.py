import importlib.util
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from jepa_maze_lab.baselines import BaselineConfig
from jepa_maze_lab.model import ModelConfig
from jepa_maze_lab.plan import EvalConfig, MPPIConfig, write_json
from jepa_maze_lab.train import TrainConfig

SPEC = importlib.util.spec_from_file_location("data_sweep", Path(__file__).parents[1] / "scripts" / "data_sweep.py")
sweep = importlib.util.module_from_spec(SPEC)
sys.modules["data_sweep"] = sweep  # dataclasses resolve annotations through sys.modules
SPEC.loader.exec_module(sweep)


def tiny(root: Path) -> "sweep.Settings":
    return sweep.Settings(
        root=root,
        device="cpu",
        world_model=TrainConfig(steps=2, batch_size=4, horizon=4, probe_frames=32, log_every=1,
                                model=ModelConfig(embed_dim=32, gru_layers=1)),
        baseline=BaselineConfig(steps=2, batch=8),
        eval=EvalConfig(n_pairs=4, budget=3),
        mppi=MPPIConfig(horizon=4, samples=8),
    )


def test_points_make_the_paper_datasets():
    q = sweep.Point("quality", 0.02).collect_config(seed=1)
    assert q.good_fraction == 0.02 and q.n_transitions == sweep.DEFAULT_TRANSITIONS and q.seed == 1
    n = sweep.Point("size", 5000).collect_config(seed=2)
    assert n.good_fraction == 1.0 and n.n_transitions == 5000 and n.seed == 2
    assert sweep.ANCHOR.collect_config(seed=2) == sweep.CollectConfig()  # the default dataset, seed 0
    assert sweep.ANCHOR.dataset(2) == "default" and sweep.Point("size", 5000).dataset(1) == "sweep/size-5000-s1"
    assert sweep.ANCHOR.x("quality") == 1.0 and sweep.ANCHOR.x("size") == sweep.DEFAULT_TRANSITIONS


def test_plan_runs_seed_zero_on_the_grid_then_key_points_then_gcbc():
    cells = sweep.plan()
    assert len(cells) == len(set(cells))
    names = [c.name for c in cells]
    grid = 1 + len(sweep.QUALITY) + len(sweep.SIZE)
    first = cells[: 2 * grid]
    assert {c.seed for c in first} == {0} and {c.method for c in first} == {"pldm", "gciql"}
    later = [c for c in cells if c.seed > 0]
    assert {c.point for c in later} == {sweep.ANCHOR, *sweep.KEY}
    assert all(c.method == "gcbc" for c in cells[names.index("default-gcbc-s0"):])
    assert sum(c.method == "gcbc" for c in cells) == grid + 2 * (1 + len(sweep.KEY))


def record(point: str, method: str, seed: int, successes: int, n: int = 10) -> dict:
    return {"point": point, "method": method, "seed": seed, "successes": successes, "n_pairs": n,
            "success_rate": successes / n, "success_rate_cross": 0.0, "success_rate_same_room": 1.0}


def test_aggregate_means_seeds_and_puts_the_anchor_on_both_axes():
    recs = [record("default", "pldm", s, k) for s, k in ((0, 9), (1, 7), (2, 8))]
    recs += [record("quality-0", "gciql", 0, 3), record("size-5000", "pldm", 0, 5)]
    out = sweep.aggregate(recs)
    a = out["quality"]["default"]["pldm"]
    assert a["seeds"] == [0, 1, 2] and a["mean"] == pytest.approx(0.8)
    assert a["sem"] == pytest.approx(0.1 / 3**0.5)
    assert a["pooled_ci95"] == list(sweep.wilson_interval(24, 30))
    assert out["size"]["default"]["pldm"] == a and out["size"]["default"]["x"] == sweep.DEFAULT_TRANSITIONS
    assert out["quality"]["quality-0"]["gciql"]["sem"] is None
    assert "quality-0" not in out["size"] and out["size"]["size-5000"]["x"] == 5000


def test_anchor_reuses_earlier_measures(tmp_path):
    s = tiny(tmp_path)
    pldm, gciql = sweep.Cell(sweep.ANCHOR, "pldm", 1), sweep.Cell(sweep.ANCHOR, "gciql", 1)
    assert not sweep.is_done(pldm, s)
    write_json(tmp_path / "eval" / "ablation" / "full-s1.json", {**record("x", "x", 9, 8), "ci95": [0.5, 0.9],
                                                                  "mean_final_distance": 5.0})
    write_json(tmp_path / "baselines" / "default-gciql-s1" / "eval.json",
               {**record("x", "x", 9, 5), "ci95": [0.2, 0.8], "mean_final_distance": 9.0})
    assert sweep.is_done(pldm, s) and sweep.is_done(gciql, s)
    rec = sweep.run_cell(pldm, s)
    assert rec["point"] == "default" and rec["method"] == "pldm" and rec["seed"] == 1 and rec["success_rate"] == 0.8
    assert rec["source"].endswith("full-s1.json")
    assert sweep.run_cell(gciql, s)["success_rate"] == 0.5
    assert not (tmp_path / "eval" / "sweep").exists()  # nothing trained, nothing written


def test_anchor_measured_before_its_dataset_is_not_reused(tmp_path):
    s = tiny(tmp_path)
    cell = sweep.Cell(sweep.ANCHOR, "gciql", 0)
    source = tmp_path / "baselines" / "default-gciql-s0" / "eval.json"
    write_json(source, {**record("x", "x", 0, 5), "ci95": [0.2, 0.8], "mean_final_distance": 9.0})
    meta = tmp_path / "datasets" / "default" / "meta.json"
    write_json(meta, {})
    os.utime(source, (1_000, 1_000))  # measured before the dataset was collected again
    assert not sweep.is_done(cell, s) and sweep.load_record(cell, s) is None
    os.utime(meta, (500, 500))  # dataset older than the result: reusable
    assert sweep.is_done(cell, s) and sweep.load_record(cell, s)["success_rate"] == 0.5


@pytest.mark.parametrize("method", ["pldm", "gciql"])
def test_cell_trains_evaluates_and_resumes(tmp_path, method, monkeypatch):
    s = tiny(tmp_path)
    cell = sweep.Cell(sweep.Point("size", 400), method, 1)
    rec = sweep.run_cell(cell, s)
    assert rec["n_pairs"] == 4 and 0.0 <= rec["success_rate"] <= 1.0
    assert rec["dataset"] == "sweep/size-400-s1" and rec["dataset_stats"]["good_fraction"] == 1.0
    assert (tmp_path / "datasets" / "sweep" / "size-400-s1" / "meta.json").exists()
    assert json.loads(s.eval_path(cell).read_text())["success_rate"] == rec["success_rate"]
    model = s.model_dir(cell) / ("model.pt" if method == "pldm" else "agent.pt")
    assert model.exists()

    # A finished cell is read back; a trained model without its evaluation is reloaded, not retrained.
    def refuse(*args, **kwargs):
        raise AssertionError("retrained")

    monkeypatch.setattr(sweep, "train_world_model", refuse)
    monkeypatch.setattr(sweep, "train_baseline", refuse)
    assert sweep.run_cell(cell, s) == json.loads(json.dumps(rec))  # read back from its JSON
    s.eval_path(cell).unlink()
    assert sweep.run_cell(cell, s)["n_pairs"] == 4


def test_budget_stops_before_a_cell_that_does_not_fit(tmp_path, monkeypatch):
    s = tiny(tmp_path)
    cells = [sweep.Cell(sweep.Point("size", 400), "gcbc", 0), sweep.Cell(sweep.Point("size", 400), "pldm", 0)]
    ran = []
    monkeypatch.setattr(sweep, "run_cell", lambda c, s: ran.append(c) or record(c.point.name, c.method, c.seed, 1))
    assert sweep.run(cells, s, minutes=0.0) == cells and ran == []
    monkeypatch.setitem(sweep.ESTIMATE_MINUTES, "pldm", 1e9)
    assert sweep.run(cells, s, minutes=10.0) == cells[1:] and ran == cells[:1]
    assert sweep.run(cells, s, minutes=None) == [] and ran == [cells[0], *cells]


def test_summary_writes_the_figure(tmp_path):
    s = tiny(tmp_path)
    for c, k in ((sweep.Cell(sweep.ANCHOR, "pldm", 0), 8), (sweep.Cell(sweep.Point("quality", 0.0), "pldm", 0), 6),
                 (sweep.Cell(sweep.Point("size", 5000), "gciql", 0), 4)):
        write_json(s.eval_path(c), {**record(c.point.name, c.method, c.seed, k), "ci95": [0, 1]})
    out = sweep.summarise(sweep.plan(), s)
    assert out["quality"]["quality-0"]["pldm"]["mean"] == 0.6 and out["size"]["default"]["pldm"]["mean"] == 0.8
    assert (tmp_path / "eval" / "sweep" / "data_sweep.png").exists()
    assert (tmp_path / "eval" / "sweep" / "summary.json").exists()


def test_dataset_made_by_another_generator_is_refused(tmp_path):
    s = tiny(tmp_path)
    cell = sweep.Cell(sweep.Point("size", 400), "pldm", 0)
    expected = cell.point.collect_config(0)
    assert expected.door_fraction == 0.6  # PLDM's cross_wall_rate, from the generator's defaults
    sweep.collect(replace(expected, door_fraction=0.0)).save(tmp_path / "datasets" / cell.point.dataset(0))
    with pytest.raises(ValueError, match="collected with"):
        sweep.dataset(cell, s)
    fresh = sweep.Cell(sweep.Point("size", 400), "pldm", 1)
    assert sweep.dataset(fresh, s).config == fresh.point.collect_config(1)
