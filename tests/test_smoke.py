import pytest

import jepa_maze_lab


def test_package_imports():
    assert jepa_maze_lab.__version__ == "0.1.0"


def test_core_dependencies_import():
    import matplotlib
    import numpy
    import sklearn
    import torch

    assert torch.zeros(2).sum().item() == 0.0
    assert numpy and matplotlib and sklearn


def test_data_dir_reads_env(monkeypatch, tmp_path):
    monkeypatch.setenv("JEPA_MAZE_LAB_DATA", str(tmp_path))
    assert jepa_maze_lab.data_dir() == tmp_path


def test_data_dir_requires_env(monkeypatch):
    monkeypatch.delenv("JEPA_MAZE_LAB_DATA", raising=False)
    with pytest.raises(RuntimeError):
        jepa_maze_lab.data_dir()
