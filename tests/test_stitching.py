import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "stitching.py"
spec = importlib.util.spec_from_file_location("stitching", SCRIPT)
stitching = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stitching)


def test_datasets_hold_the_same_number_of_transitions():
    for name, cfg in stitching.DATASETS.items():
        transitions = cfg.n_trajectories * (cfg.length - 1)
        assert 3_000_000 <= transitions < 3_000_000 + cfg.length, name
        assert cfg.length - 1 >= 16, name  # one training sequence (H = 16) fits
    assert [stitching.DATASETS[n].length for n in stitching.LENGTHS] == [91, 65, 33, 17]
    assert stitching.DATASETS["confined"].confine
    assert all(n in stitching.DATASETS for n, _ in stitching.PLAN)


def test_parse_cells():
    assert stitching.parse_cells(["T17:2", "confined:0"]) == [("T17", 2), ("confined", 0)]
    assert stitching.parse_cells(None) == list(stitching.PLAN)
    with pytest.raises(SystemExit):
        stitching.parse_cells(["T12:0"])


def test_summarize_averages_over_seeds():
    def rec(name, method, seed, rate):
        return {"dataset": name, "method": method, "seed": seed, "data": {"crossed_fraction": 0.3, "length": 91},
                "success_rate": rate, "success_rate_cross": rate / 2, "success_rate_same_room": 1.0}

    rows = stitching.summarize([rec("T91", "pldm", 1, 0.8), rec("T91", "pldm", 0, 0.6), rec("T17", "gciql", 0, 0.2)])
    assert [(r["dataset"], r["method"]) for r in rows] == [("T91", "pldm"), ("T17", "gciql")]
    assert rows[0]["seeds"] == [0, 1]
    assert rows[0]["success_rate_mean"] == pytest.approx(0.7)
    assert rows[0]["success_rate_cross_std"] == pytest.approx(0.05)


def test_pipeline_end_to_end_and_resumes(monkeypatch, tmp_path):
    monkeypatch.setenv("JEPA_MAZE_LAB_DATA", str(tmp_path))
    stats = stitching.collect_datasets("t", ["T17", "confined"], transitions=1800)
    assert stats[1]["crossed_fraction"] == 0.0
    eval_cfg = stitching.EvalConfig(n_pairs=2, budget=2)
    cells = [("T17", 0), ("confined", 0)]
    stitching.run("t", cells, "cpu", eval_cfg, pldm_steps=2, baseline_steps=2, max_minutes=None)
    paths = [stitching.eval_path("t", n, m, s) for n, s in cells for m in stitching.METHODS]
    assert all(p.exists() for p in paths)
    first = paths[0].stat().st_mtime_ns
    stitching.run("t", cells, "cpu", eval_cfg, pldm_steps=2, baseline_steps=2, max_minutes=None)
    assert paths[0].stat().st_mtime_ns == first  # finished pieces are skipped
    summary = stitching.report("t")
    assert summary["records"] == 4 and len(summary["rows"]) == 4
    assert (tmp_path / "eval" / "t" / "figure.png").exists()
    assert json.loads(paths[0].read_text())["model"]["train_config"]["dataset"] == "t-T17"


def test_report_takes_t91_from_the_runs_on_the_corrected_default_data(monkeypatch, tmp_path):
    monkeypatch.setenv("JEPA_MAZE_LAB_DATA", str(tmp_path))
    stats = {"crossed_fraction": 0.34, "length": 91}
    default = stitching.replace(stitching.DATASETS["T91"], n_transitions=3_000_000)  # same trajectories
    meta = tmp_path / "datasets" / "default" / "meta.json"
    stitching.write_json(meta, {"config": default.to_dict(), "stats": stats})
    rates = {"success_rate": 0.9, "success_rate_cross": 0.8, "success_rate_same_room": 1.0}
    bench = stitching.EvalConfig().to_dict()

    def pldm(seed, **train):
        return {"seed": seed, "planner": {"type": "mppi", **stitching.MPPIConfig().to_dict()}, "eval_config": bench,
                "train_config": {**stitching.TrainConfig(dataset="default", seed=seed).to_dict(), **train}, **rates}

    def gciql(seed, **cfg):
        config = {**stitching.BaselineConfig(method="gciql", seed=seed).to_dict(), **cfg}
        return {"seed": seed, "dataset": "default", "config": config, "eval_config": bench, **rates}

    for seed in (0, 1, 2):
        stitching.write_json(tmp_path / "eval" / "ablation" / f"full-s{seed}.json", pldm(seed))
    for seed in (0, 1):
        stitching.write_json(tmp_path / "baselines" / f"default-gciql-s{seed}" / "eval.json", gciql(seed))
    stitching.write_json(tmp_path / "eval" / "t" / "T17-pldm-s0.json", {
        "dataset": "T17", "method": "pldm", "seed": 0, "data": {"crossed_fraction": 0.45, "length": 17}, **rates})
    rows = stitching.report("t")["rows"]
    assert [(r["dataset"], r["method"], r["seeds"]) for r in rows] == [
        ("T91", "pldm", [0, 1, 2]), ("T91", "gciql", [0, 1]), ("T17", "pldm", [0])]

    # A run saved before a training field existed reads it as its default and still counts.
    older = pldm(2)
    del older["train_config"]["loss"]["regularise_first_only"]
    stitching.write_json(tmp_path / "eval" / "ablation" / "full-s2.json", older)
    assert stitching.report("t")["rows"][0]["seeds"] == [0, 1, 2]

    # Any source that differs from the default run on the corrected data cannot stand for T91.
    bad = [
        (tmp_path / "eval" / "ablation" / "full-s1.json", pldm(1, dataset="default-v1")),
        (tmp_path / "baselines" / "default-gciql-s1" / "eval.json", gciql(1, alpha=0.003)),
        (meta, {"config": stitching.replace(default, door_fraction=0.0).to_dict(), "stats": stats}),
    ]
    for path, payload in bad:
        good = json.loads(path.read_text())
        stitching.write_json(path, payload)
        with pytest.raises(ValueError):
            stitching.report("t")
        stitching.write_json(path, good)
    assert len(stitching.report("t")["rows"]) == 3
