import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_maze_lab.baselines import Agent, BaselineConfig, GoalSampler, _to_device
from jepa_maze_lab.data import META, CollectConfig, Trajectories, collect, concat, dataset_layout
from jepa_maze_lab.env import Layout
from jepa_maze_lab.plan import EvalConfig, MPPIConfig
from jepa_maze_lab.train import split

SPEC = importlib.util.spec_from_file_location("layouts", Path(__file__).parents[1] / "scripts" / "layouts.py")
layouts = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = layouts  # dataclasses look their module up there
SPEC.loader.exec_module(layouts)

A, B = Layout(door_y=10, door_width=7), Layout(door_y=46, door_width=11)


@pytest.fixture(scope="module")
def mixed() -> Trajectories:
    parts = [collect(CollectConfig(n_transitions=30 * 40, length=31, seed=s, layout=lay)) for s, lay in enumerate((A, B))]
    return concat(parts)


# Multi-layout datasets.


def test_concat_keeps_each_trajectory_layout(mixed):
    assert mixed.layouts == (A, B)
    assert (mixed.part[:40] == 0).all() and (mixed.part[40:] == 1).all()
    for i in (0, 39, 40, 79):
        frames = mixed.observations(i)
        assert (frames[:, 1] == mixed.layouts[mixed.part[i]].wall_image()).all()
        assert (frames[:, 0] == mixed.layouts[mixed.part[i]].render(mixed.positions[i])[:, 0]).all()


def test_sample_renders_each_window_with_its_layout(mixed):
    b = mixed.sample(np.random.default_rng(0), 64, 5)
    walls = b["obs"][:, :, 1]
    is_a = (walls == A.wall_image()).all(axis=(1, 2, 3))
    is_b = (walls == B.wall_image()).all(axis=(1, 2, 3))
    assert (is_a ^ is_b).all() and is_a.any() and is_b.any()


def test_single_layout_accessors_refuse_a_mixed_dataset(mixed):
    with pytest.raises(ValueError):
        mixed.layout
    with pytest.raises(ValueError):
        concat([])


def test_split_and_save_keep_the_parts(mixed, tmp_path):
    train, held = split(mixed, 0.25, 0)
    assert len(train) + len(held) == len(mixed)
    assert train.layouts == held.layouts == mixed.layouts
    assert set(held.part) == {0, 1}
    mixed.save(tmp_path)
    again = Trajectories.load(tmp_path)
    assert again.layouts == mixed.layouts and (again.part == mixed.part).all()
    assert again.stats() == mixed.stats()


def test_load_reads_a_dataset_saved_before_parts(tmp_path):
    t = collect(CollectConfig(n_transitions=300, length=31, seed=1, layout=B))
    np.savez(tmp_path / "trajectories.npz", positions=t.positions, actions=t.actions, good=t.good)
    (tmp_path / META).write_text(json.dumps({"config": t.config.to_dict()}))
    again = Trajectories.load(tmp_path)
    assert again.layout == B and (again.part == 0).all()


def test_baseline_batches_use_the_layout_of_their_trajectory(mixed):
    raw = GoalSampler(mixed, np.random.default_rng(0)).sample(128, BaselineConfig(method="gciql"))
    batch = _to_device(mixed, raw, torch.device("cpu"))
    want = np.stack([lay.wall_image() for lay in mixed.layouts])[mixed.part[raw["traj"]]]
    for key in ("obs", "next_obs", "actor_goal", "value_goal"):
        assert (batch[key][:, 1].numpy() == want).all(), key
    assert "traj" not in batch


def test_agent_checkpoint_keeps_its_layouts(tmp_path):
    agent = Agent(BaselineConfig(method="gcbc", hidden=32), (A, B))
    agent.save(tmp_path)
    assert Agent.load(tmp_path).layouts == (A, B)
    # Checkpoints written before multi-layout data hold one ``layout``.
    state = torch.load(tmp_path / "agent.pt", weights_only=True)
    state["layout"] = state.pop("layouts")[0]
    torch.save(state, tmp_path / "agent.pt")
    assert Agent.load(tmp_path).layouts == (A,)


def test_saved_datasets_give_their_layout_to_every_reader(tmp_path, monkeypatch):
    # Trajectories.save writes ``configs``; the ablation summary used to read ``config``.
    root = tmp_path / "data"
    collect(CollectConfig(n_transitions=300, length=31, seed=1, layout=B)).save(root / "datasets" / "one")
    assert dataset_layout(root / "datasets" / "one") == B
    concat([collect(CollectConfig(n_transitions=300, length=31, seed=s, layout=lay)) for s, lay in enumerate((A, B))]).save(
        root / "datasets" / "mixed"
    )
    with pytest.raises(ValueError):
        dataset_layout(root / "datasets" / "mixed")
    spec = importlib.util.spec_from_file_location("ablation_script", Path(__file__).parents[1] / "scripts" / "ablation.py")
    ablation = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ablation
    spec.loader.exec_module(ablation)
    monkeypatch.setenv("JEPA_MAZE_LAB_DATA", str(root))
    monkeypatch.setattr(sys, "argv", ["ablation.py", "--summary-only", "--dataset", "one", "--out", "abl"])
    ablation.main()
    assert (root / "eval" / "abl" / "summary.json").exists()


# The experiment's layouts.


def test_test_doors_are_never_trained_on():
    train_y = {lay.door_y for lay in layouts.train_pool()}
    for lay in layouts.test_layouts():
        assert lay.door_y not in train_y
        assert min(abs(lay.door_y - y) for y in train_y) >= 6
    assert len(set(layouts.train_pool())) == len(layouts.train_pool()) >= max(layouts.NS)


def test_training_layouts_are_nested_and_seeded():
    for seed in (0, 1):
        sets = [layouts.training_indices(n, seed) for n in layouts.NS]
        for small, large in zip(sets, sets[1:]):
            assert large[: len(small)] == small
    assert layouts.training_indices(10, 0) != layouts.training_indices(10, 1)


def test_dataset_splits_the_budget_evenly():
    d = layouts.dataset(3, 0, transitions=30 * 30, length=31)
    pool = layouts.train_pool()
    assert d.layouts == tuple(pool[i] for i in layouts.training_indices(3, 0))
    assert np.bincount(d.part).tolist() == [10, 10, 10]
    first = layouts.dataset(1, 0, transitions=30 * 10, length=31)
    np.testing.assert_array_equal(first.positions, d.positions[:10])


def test_spread_never_leaves_a_layout_empty():
    assert layouts.spread(50, 4) == [13, 13, 12, 12]
    assert layouts.spread(50, 1) == [50]
    assert layouts.spread(2, 3) == [1, 1]


def test_wall_swap_replaces_the_walls_channel_only():
    seen = {}

    def policy(obs, goal):
        seen["obs"], seen["goal"] = obs, goal
        return np.zeros((len(obs), 2))

    swap = layouts.WallSwap(policy, A.wall_image())
    obs = B.render(np.array([[20.0, 30.0], [40.0, 12.0]]))
    goal = B.render(np.array([[44.0, 30.0], [15.0, 50.0]]))
    swap(obs, goal)
    assert (seen["obs"][:, 1] == A.wall_image()).all() and (seen["goal"][:, 1] == A.wall_image()).all()
    assert (seen["obs"][:, 0] == obs[:, 0]).all() and (seen["goal"][:, 0] == goal[:, 0]).all()
    assert (obs[:, 1] == B.wall_image()).all()  # the caller's frames are untouched


def test_cells_run_resume_and_summarise(tmp_path):
    s = layouts.Settings(
        transitions=30 * 20, pldm_steps=2, baseline_steps=2, unseen_pairs=2, seen_pairs=2, prediction_trajectories=60,
        eval=EvalConfig(budget=3), mppi=MPPIConfig(horizon=4, samples=8),
    )
    cpu = torch.device("cpu")
    for method in layouts.METHODS:
        rec = layouts.run_cell(method, 3, 0, s, tmp_path, cpu, swap=True)
        assert rec["unseen"]["n_pairs"] == 2 * len(layouts.TEST_DOOR_Y)
        assert len(rec["unseen"]["per_layout"]) == len(layouts.TEST_DOOR_Y)
        assert len(rec["train_layouts"]) == 3 and "swapped" in rec
        assert all(p["cross"] for r in rec["unseen"]["per_layout"] for p in r["pairs"])
    pldm = json.loads((tmp_path / "cells" / "pldm-n3-s0.json").read_text())
    assert set(pldm["prediction"]) == {"seen", "unseen"} and pldm["prediction"]["unseen"]["relative_mse"] > 0

    # A second call reuses the model and every measure already taken.
    stamp = (tmp_path / "models" / "gciql-n3-s0" / "agent.pt").stat().st_mtime_ns
    again = layouts.run_cell("gciql", 3, 0, s, tmp_path, cpu, swap=True)
    assert (tmp_path / "models" / "gciql-n3-s0" / "agent.pt").stat().st_mtime_ns == stamp
    assert again["unseen"] == rec["unseen"]

    summary = layouts.summarise(tmp_path)
    assert summary["cells"] == 2
    assert set(summary["table"]) == {"pldm", "gciql"}
    row = summary["table"]["pldm"]["3"]
    assert "unseen_mean" in row
    assert row["unseen_swap_seeds"] == row["unseen"]  # every cell here has its swap test
    layouts.draw(summary, tmp_path / "layouts.png")
    assert (tmp_path / "layouts.png").stat().st_size > 0
