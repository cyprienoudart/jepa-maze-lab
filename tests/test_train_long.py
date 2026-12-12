import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from jepa_maze_lab.baselines import BaselineConfig
from jepa_maze_lab.diagnostics import SensitivityConfig
from jepa_maze_lab.model import ModelConfig
from jepa_maze_lab.plan import EvalConfig, MPPIConfig, write_json
from jepa_maze_lab.train import Trainer, TrainConfig, load_run

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("train_long", SCRIPTS / "train_long.py")
long = importlib.util.module_from_spec(SPEC)
sys.modules["train_long"] = long  # dataclasses resolve annotations through sys.modules
SPEC.loader.exec_module(long)
sweep = long.data_sweep


def tiny(root: Path) -> "long.Settings":
    return long.Settings(
        root=root,
        sweep=sweep.Settings(
            root=root,
            device="cpu",
            world_model=TrainConfig(steps=2, batch_size=4, horizon=4, probe_frames=32, log_every=1,
                                    model=ModelConfig(channels=(4, 8), embed_dim=16, gru_layers=1, idm_hidden=8)),
            baseline=BaselineConfig(steps=2, batch=8),
            eval=EvalConfig(n_pairs=4, budget=3),
            mppi=MPPIConfig(horizon=4, samples=8),
        ),
        cell=sweep.Cell(sweep.Point("size", 400), "pldm", 0),
        milestones=(4, 6),
        save_every=2,
        probe_every=2,
        sensitivity=SensitivityConfig(n_states=8, n_actions=3, horizons=(1, 4)),
    )


def test_defaults_extend_the_3_6_cell():
    s = long.Settings(root=Path("/data"), sweep=sweep.Settings(root=Path("/data")))
    config = s.train_config()
    assert config.dataset == "sweep/quality-0-s0" and config.seed == 0
    assert config.steps == max(long.MILESTONES) > 2000
    assert replace(config, steps=2000, device="auto") == replace(sweep.Settings(root=Path("/data")).world_model,
                                                                 dataset="sweep/quality-0-s0")
    assert s.run_dir == Path("/data/runs/long/quality-0-s0")


def test_run_trains_probes_snapshots_and_evaluates(tmp_path):
    s = tiny(tmp_path)
    assert long.run(s)
    for m in s.milestones:
        rec = json.loads(s.eval_path(m).read_text())
        assert rec["step"] == m and rec["schedule_steps"] == 6 and rec["n_pairs"] == 4
        assert set(rec["sensitivity"]["horizons"]) == {"1", "4"}
        _, config, metrics = load_run(s.snapshot(m))
        assert metrics["step"] == m and config.steps == 6
    assert [p["step"] for p in long.read_probes(s)] == [2, 4, 6]
    summary = long.summarise(s)
    assert [m["step"] for m in summary["milestones"]] == [4, 6]
    assert (s.eval_dir / "long_train.png").exists()


def test_an_interrupted_run_resumes_to_the_same_weights(tmp_path, monkeypatch):
    whole = tiny(tmp_path / "whole")
    assert long.run(whole)
    cut = tiny(tmp_path / "cut")
    assert not long.run(cut, minutes=-1.0)  # stops at once, nothing trained
    assert not (cut.run_dir / "state.pt").exists()

    # Stop after the first save: the state is on disk at step 2, nothing past it.
    calls = []
    original = Trainer.save

    def save_then_stop(self, path):
        original(self, path)
        calls.append(self.step)
        raise KeyboardInterrupt

    monkeypatch.setattr(Trainer, "save", save_then_stop)
    with pytest.raises(KeyboardInterrupt):
        long.run(cut)
    monkeypatch.setattr(Trainer, "save", original)
    assert calls == [2] and not cut.snapshot(4).exists()

    # A probe taken after the last save is dropped on resume, then taken again.
    write_json(cut.eval_dir / "probe.json", {"probes": long.read_probes(cut) + [{"step": 3}]})
    assert long.run(cut)
    assert [p["step"] for p in long.read_probes(cut)] == [2, 4, 6]
    for m in whole.milestones:
        a, _, _ = load_run(whole.snapshot(m))
        b, _, _ = load_run(cut.snapshot(m))
        for (k, v1), v2 in zip(a.state_dict().items(), b.state_dict().values(), strict=True):
            assert torch.equal(v1, v2), (m, k)


def test_finished_milestones_are_not_trained_again(tmp_path, monkeypatch):
    s = tiny(tmp_path)
    assert long.run(s)
    monkeypatch.setattr(long, "trainer", lambda *a: pytest.fail("trained again"))
    monkeypatch.setattr(long, "evaluate", lambda *a: pytest.fail("evaluated again"))
    assert long.run(s)
    # A snapshot whose evaluation is missing is evaluated, not retrained.
    s.eval_path(6).unlink()
    monkeypatch.setattr(long, "evaluate", lambda *a: {"success_rate": 0.5, "paths": None, **dict.fromkeys(
        ("ci95", "successes", "n_pairs", "success_rate_cross", "success_rate_same_room", "mean_final_distance"))})
    assert long.run(s)
    assert json.loads(s.eval_path(6).read_text())["success_rate"] == 0.5


def test_a_saved_run_of_another_config_is_refused(tmp_path):
    s = tiny(tmp_path)
    assert long.run(s)
    other = replace(s, milestones=(4, 8))
    for m in other.milestones:
        other.eval_path(m).unlink(missing_ok=True)
    with pytest.raises(ValueError, match="was trained with"):
        long.run(other)
