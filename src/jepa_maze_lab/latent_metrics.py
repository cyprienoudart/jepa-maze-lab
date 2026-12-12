"""Measures of a world model's latent map, and how well they predict planning success.

The question (3.11): does a measure of the latent map predict whether the MPPI planner
reaches its goals? The measures split in two, because the planner needs both parts of
the model and they fail separately (3.6, 3.14: a good encoder with a predictor that
ignores the action):

Encoder (the map itself, from frames only), on frames drawn uniformly in the free space
of each layout, the same frames for every model:

- ``rankme``: effective rank of the embeddings (:func:`jepa_maze_lab.train.rankme`);
- ``probe_r2``: R^2 of a linear position probe, fitted on half the frames, scored on the
  other half (:func:`jepa_maze_lab.train.probe_r2`);
- ``geodesic_global`` / ``geodesic_local``: Spearman correlation between latent and
  geodesic (around the wall) distances, over all pairs / pairs under
  :data:`LOCAL_RADIUS` (:func:`distance_agreement`, first used in 3.5);
- ``wall_gap``: ``geodesic_global`` minus the same correlation against straight-line
  distances: above 0 when the map keeps the two sides of the wall apart;
- ``h1_*``: spurious loops (:func:`h1_measures`), with the conventions of the sister
  project jepa-maze-topology (normalized cloud, kNN graph distances for several k,
  ripser on landmarks, null test against shuffled clouds); ``h1_longest_k10`` in tables;

Predictor (how the map moves with the action), from :func:`jepa_maze_lab.diagnostics.action_sensitivity`
(3.14) on start states of a small dataset collected on each layout:

- ``sensitivity_h<h>``: spread of the predicted embeddings across action sequences over
  the spread of the encodings actually reached (1 exact, 0 action ignored);
- ``alignment_h<h>``: cosine between predicted and true variations.

Then, over a population of models: :func:`spearman` with a bootstrap interval over
models (:func:`bootstrap_spearman`), and :func:`loo_r2`, the leave-one-out R^2 of a
linear fit of success on the ranks of a set of measures, to ask whether encoder
measures alone are enough.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from ripser import ripser
from scipy.sparse.csgraph import shortest_path
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.neighbors import kneighbors_graph

from jepa_maze_lab.data import CollectConfig, collect
from jepa_maze_lab.diagnostics import SensitivityConfig, action_sensitivity
from jepa_maze_lab.env import Layout
from jepa_maze_lab.train import embed, probe_r2, rankme

ENCODER = ("rankme", "probe_r2", "geodesic_global", "geodesic_local", "wall_gap", "h1_longest_k10")
"""Encoder measures, in table order."""

LOCAL_RADIUS = 15.0
"""Geodesic distance, in pixels, under which a pair of frames counts as local (about half
a room): MPPI follows the cost from the current state, so local order matters most."""


def geodesic(layout: Layout, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest-path length between positions ``a`` and ``b`` (n, 2) of a point agent:
    the straight line inside one room, else the broken line through the door, bent at
    the doorway point closest to where the straight line meets the wall."""
    cross = layout.room(a) * layout.room(b) < 0
    dx = np.where(cross, b[:, 0] - a[:, 0], 1.0)
    y = a[:, 1] + (layout.wall_x - a[:, 0]) / dx * (b[:, 1] - a[:, 1])
    door = np.stack([np.full(len(a), float(layout.wall_x)), np.clip(y, layout.door_low + 0.5, layout.door_high - 0.5)], 1)
    via = np.linalg.norm(a - door, axis=1) + np.linalg.norm(door - b, axis=1)
    return np.where(cross, via, np.linalg.norm(a - b, axis=1))


def ranks(x: np.ndarray) -> np.ndarray:
    """Ranks from 0, ties given their average rank (as Spearman's correlation needs)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    out = np.empty(len(x))
    start = 0
    for end in np.r_[np.flatnonzero(np.diff(sorted_x)) + 1, len(x)]:
        out[order[start:end]] = (start + end - 1) / 2
        start = end
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation; NaN when either side is constant."""
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_spearman(
    x: np.ndarray, y: np.ndarray, n_boot: int = 10_000, seed: int = 0, level: float = 0.95
) -> tuple[float, float, float]:
    """Spearman correlation and its percentile bootstrap interval, resampling the pairs
    (models) with replacement; resamples where a side is constant are skipped."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    boots = np.array([spearman(x[i], y[i]) for i in idx])
    boots = boots[~np.isnan(boots)]
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(boots, [tail, 100 - tail])
    return spearman(x, y), float(lo), float(hi)


def distance_agreement(
    z: np.ndarray, pos: np.ndarray, layout: Layout, max_geodesic: float | None = None,
    n: int = 50_000, seed: int = 0, chunk: int = 10_000, euclidean: bool = False,
) -> float:
    """Spearman correlation between latent and geodesic distances over ``n`` random pairs
    of frames (only those closer than ``max_geodesic``, if given): how well the planner's
    cost, the distance to the goal embedding, orders states by how far they really are.
    1 is a perfect order, 0 none. With ``euclidean``, against the straight-line distance
    instead, which ignores the wall (the pairs kept are the same)."""
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(z), n), rng.integers(0, len(z), n)
    geo = geodesic(layout, pos[i], pos[j])
    keep = np.ones(n, bool) if max_geodesic is None else geo < max_geodesic
    i, j, geo = i[keep], j[keep], geo[keep]
    if euclidean:
        geo = np.linalg.norm(pos[i] - pos[j], axis=1)
    latent = np.concatenate([np.linalg.norm(z[i[k : k + chunk]] - z[j[k : k + chunk]], axis=1)
                             for k in range(0, len(i), chunk)])
    return spearman(latent, geo)


@dataclass(frozen=True)
class H1Config:
    """How the H1 measures sample the cloud (k, points, landmarks as in jepa-maze-topology)."""

    ks: tuple[int, ...] = (5, 10, 20)
    n_points: int = 1000
    n_landmarks: int = 400
    shuffles: int = 5
    seed: int = 0


def normalize_cloud(x: np.ndarray) -> np.ndarray:
    """Centred, unit root-mean-square radius, so bar lengths do not depend on the scale
    (the convention of jepa-maze-topology)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0)
    scale = np.sqrt((x**2).sum(axis=1).mean())
    if scale == 0:
        raise ValueError("cannot normalize a cloud reduced to one point")
    return x / scale


def knn_geodesic(x: np.ndarray, k: int) -> np.ndarray:
    """(n, n) shortest-path lengths in the symmetrized k-nearest-neighbour graph with
    Euclidean edge lengths: distances along the cloud; ``inf`` between components."""
    g = kneighbors_graph(np.asarray(x, dtype=np.float64), k, mode="distance")
    return shortest_path(g.maximum(g.T), method="D", directed=False)


def h1_bars(x: np.ndarray, k: int, n_landmarks: int) -> tuple[float, float]:
    """Longest and second-longest H1 lifetimes of the normalized cloud ``x``, in its kNN
    distances, on ``n_landmarks`` farthest-point landmarks (0 when there is no bar)."""
    dist = knn_geodesic(normalize_cloud(x), k)
    n_perm = n_landmarks if n_landmarks < len(dist) else None
    h1 = ripser(dist, distance_matrix=True, maxdim=1, n_perm=n_perm)["dgms"][1]
    life = np.sort(h1[:, 1] - h1[:, 0])[::-1] if len(h1) else np.zeros(0)
    life = life[np.isfinite(life)]
    return (float(life[0]) if len(life) else 0.0), (float(life[1]) if len(life) > 1 else 0.0)


def shuffle_columns(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each coordinate permuted on its own across points: same marginals, no structure."""
    return np.column_stack([rng.permutation(c) for c in np.asarray(x).T])


def h1_measures(x: np.ndarray, config: H1Config) -> dict:
    """Spurious loops of a cloud. Two-Rooms has no hole (two rooms joined by a door), so a
    faithful map has no H1 bar standing out; a long one is a loop the arena does not have,
    for instance a latent shortcut across the wall closing a cycle through the door.

    Per k of ``config.ks``: ``h1_longest_k<k>``, ``h1_ratio_k<k>`` (longest over second,
    0 without a bar) and the null test of jepa-maze-topology: ``h1_null_max_k<k>``, the
    longest bar over ``config.shuffles`` column-shuffled clouds, and ``h1_significant_k<k>``
    (1.0 when the real bar is longer than every shuffle's)."""
    rng = np.random.default_rng(config.seed)
    x = np.asarray(x)[rng.choice(len(x), min(config.n_points, len(x)), replace=False)]
    nulls = [shuffle_columns(x, rng) for _ in range(config.shuffles)]
    out = {}
    for k in config.ks:
        longest, second = h1_bars(x, k, config.n_landmarks)
        null = max(h1_bars(y, k, config.n_landmarks)[0] for y in nulls) if nulls else float("nan")
        out[f"h1_longest_k{k}"] = longest
        out[f"h1_ratio_k{k}"] = longest / second if second > 0 else 0.0
        out[f"h1_null_max_k{k}"] = null
        out[f"h1_significant_k{k}"] = float(longest > null)
    return out


@dataclass(frozen=True)
class MapConfig:
    """What the measures are taken on; the same for every model of a population."""

    n_frames: int = 2048
    """Frames per layout, uniform in the free space (half fit the probe, half score it)."""
    start_transitions: int = 90 * 400
    """Size of the small dataset, collected on each layout, the start states come from."""
    sensitivity: SensitivityConfig = SensitivityConfig()
    h1: H1Config = H1Config()
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def map_frames(layout: Layout, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` frames uint8 (n, C, H, W) at positions (n, 2) drawn uniformly in the free space,
    doorway included (:meth:`Layout.sample_free` leaves it out, and without it the sampled
    space has a hole at the door that H1 would report)."""
    rng = np.random.default_rng(seed)
    lo, hi = layout.free_box
    pos = np.empty((0, 2))
    while len(pos) < n:
        cand = rng.uniform(lo, hi, (2 * n, 2))
        pos = np.concatenate([pos, cand[layout.is_free(cand)]])
    pos = pos[:n]
    return layout.render(pos), pos


def encoder_measures(model: torch.nn.Module, layout: Layout, config: MapConfig) -> dict:
    """The encoder measures of the module docstring on one layout."""
    obs, pos = map_frames(layout, config.n_frames, config.seed)
    z = embed(model, obs)
    half = len(z) // 2
    geo = distance_agreement(z, pos, layout, seed=config.seed)
    return {
        "rankme": rankme(z),
        "probe_r2": probe_r2(z[:half], pos[:half], z[half:], pos[half:]),
        "geodesic_global": geo,
        "geodesic_local": distance_agreement(z, pos, layout, max_geodesic=LOCAL_RADIUS, seed=config.seed),
        "wall_gap": geo - distance_agreement(z, pos, layout, seed=config.seed, euclidean=True),
        **h1_measures(z, config.h1),
    }


def predictor_measures(model: torch.nn.Module, layout: Layout, config: MapConfig) -> dict:
    """The predictor measures of the module docstring on one layout."""
    starts = collect(CollectConfig(n_transitions=config.start_transitions, seed=config.seed, layout=layout))
    device = next(model.parameters()).device
    res = action_sensitivity(model, starts, config.sensitivity, device=device)
    out = {}
    for h, m in res["horizons"].items():
        out[f"sensitivity_h{h}"] = m["sensitivity"]
        out[f"alignment_h{h}"] = m["alignment"]
    return out


def map_measures(model: torch.nn.Module, layouts: list[Layout], config: MapConfig | None = None) -> dict:
    """Every measure, averaged over ``layouts`` (one value per layout under ``per_layout``)."""
    config = config or MapConfig()
    rows = [encoder_measures(model, lay, config) | predictor_measures(model, lay, config) for lay in layouts]
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return mean | {"per_layout": [{"layout": lay.to_dict(), **r} for lay, r in zip(layouts, rows)]}


def loo_r2(features: np.ndarray, y: np.ndarray) -> float:
    """Leave-one-out R^2 of a linear fit of ``y`` on the ranks of each column of
    ``features`` (n, k): how much of ``y`` a set of measures predicts on a model it has
    not seen. Ranks, because the measures are monotone but far from linear in success."""
    x = np.column_stack([ranks(c) for c in np.asarray(features, float).reshape(len(y), -1).T])
    y = np.asarray(y, float)
    pred = cross_val_predict(LinearRegression(), x, y, cv=LeaveOneOut())
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
