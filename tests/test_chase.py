import numpy as np
import pytest
import torch

from jepa_maze_lab.chase import (
    ChaseConfig,
    StayPut,
    StraightFlee,
    chase,
    chase_starts,
    door_waypoints,
    flee_cost,
    next_waypoint,
    positions,
    pursue,
    visible,
)
from jepa_maze_lab.env import MAX_STEP, Layout
from jepa_maze_lab.plan import MPPIConfig, MPPIPlanner, RandomPolicy, goal_distance

LAYOUT = Layout()


class PositionModel:
    """A perfect world model without walls: the embedding is the agent's position."""

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(positions(obs.numpy())).float()

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return z0[:, None] + actions.cumsum(dim=1)


def geodesic(src, dst):
    return next_waypoint(LAYOUT, np.atleast_2d(src), np.atleast_2d(dst))[1][0]


def test_waypoints_are_free_and_the_wall_blocks_sight():
    assert LAYOUT.is_free(door_waypoints(LAYOUT)).all()
    assert visible(LAYOUT, np.array([10.0, 40.0]), np.array([20.0, 50.0]))
    assert not visible(LAYOUT, np.array([20.0, 40.0]), np.array([45.0, 40.0]))
    assert visible(LAYOUT, np.array([20.0, 10.0]), np.array([45.0, 10.0]))  # through the door


def test_shortest_path_goes_around_the_wall_through_the_door():
    src, dst = np.array([20.0, 40.0]), np.array([45.0, 40.0])
    way, length = next_waypoint(LAYOUT, src[None], dst[None])
    corner = door_waypoints(LAYOUT)[1]  # left side, lower edge of the door
    assert np.allclose(way[0], corner)
    other = door_waypoints(LAYOUT)[3]
    expected = np.linalg.norm(corner - src) + np.linalg.norm(other - corner) + np.linalg.norm(dst - other)
    assert length[0] == pytest.approx(expected)
    # Same room: straight line.
    assert geodesic([10.0, 40.0], [20.0, 50.0]) == pytest.approx(np.hypot(10, 10))


def test_pursuer_walks_its_speed_without_entering_walls_and_reaches_a_still_target():
    rng = np.random.default_rng(0)
    pursuer = LAYOUT.sample_free(rng, 200)
    target = LAYOUT.sample_free(rng, 200)
    before = next_waypoint(LAYOUT, pursuer, target)[1]
    for _ in range(60):
        moved = pursue(LAYOUT, pursuer, target, 1.0)
        assert LAYOUT.is_free(moved).all()
        assert (np.linalg.norm(moved - pursuer, axis=-1) <= 1.0 + 1e-9).all()
        pursuer = moved
    after = next_waypoint(LAYOUT, pursuer, target)[1]
    # Each step shortens the path by the step, until the target is reached; turning
    # inside the offset waypoints may cut a corner by a fraction of a pixel more.
    expected = np.maximum(before - 60.0, 0.0)
    assert (after <= expected + 1e-6).all() and (after >= expected - 1.0).all()
    assert (after[before < 55.0] == 0.0).all()


def test_starts_are_far_apart_and_do_not_depend_on_speed():
    a, p = chase_starts(LAYOUT, ChaseConfig(n_episodes=50, speed=0.5, seed=3))
    a2, p2 = chase_starts(LAYOUT, ChaseConfig(n_episodes=50, speed=1.0, seed=3))
    assert np.array_equal(a, a2) and np.array_equal(p, p2)
    assert (np.linalg.norm(a - p, axis=-1) >= 10.0).all()
    assert LAYOUT.is_free(a).all() and LAYOUT.is_free(p).all()


def test_positions_read_back_the_rendered_point():
    pos = LAYOUT.sample_free(np.random.default_rng(1), 20)
    assert np.allclose(positions(LAYOUT.render(pos)), pos, atol=0.05)


def test_flee_cost_is_the_opposite_of_the_goal_cost():
    pred, target = torch.randn(2, 3, 4, 5), torch.randn(2, 5)
    assert torch.allclose(flee_cost(pred, target), -goal_distance(pred, target))


def test_still_agent_is_caught_and_survival_is_monotone_in_speed():
    cfg = ChaseConfig(n_episodes=30, steps=100, speed=2.0, seed=0)
    res = chase(StayPut(), LAYOUT, cfg)
    assert res["survival_rate"] == 0.0
    assert all(e["caught_at"] is not None for e in res["episodes"])
    assert res["agent_paths"].shape == res["pursuer_paths"].shape == (30, 101, 2)
    slow = chase(StraightFlee(), LAYOUT, ChaseConfig(n_episodes=30, speed=0.5, seed=0))
    fast = chase(StraightFlee(), LAYOUT, ChaseConfig(n_episodes=30, speed=1.0, seed=0))
    assert slow["mean_steps_survived"] >= fast["mean_steps_survived"]


def test_caught_at_matches_the_recorded_paths():
    res = chase(RandomPolicy(0), LAYOUT, ChaseConfig(n_episodes=20, speed=0.75, seed=1))
    for i, e in enumerate(res["episodes"]):
        d = np.linalg.norm(res["agent_paths"][i] - res["pursuer_paths"][i], axis=-1)
        if e["survived"]:
            assert (d[1:] > 1.4).all()
        else:
            assert (d[1 : e["caught_at"]] > 1.4).all()


def test_mppi_flees_with_a_perfect_model_and_the_flipped_cost():
    """Same planner class as goal reaching, cost flipped: it outlives a still agent."""
    planner = MPPIPlanner(PositionModel(), MPPIConfig(horizon=8, samples=64, seed=0), cost=flee_cost)
    cfg = ChaseConfig(n_episodes=16, steps=100, speed=0.75, seed=2)
    res = chase(planner, LAYOUT, cfg)
    still = chase(StayPut(), LAYOUT, cfg)
    assert res["mean_steps_survived"] > still["mean_steps_survived"] + 5
    assert res["survival_rate"] > still["survival_rate"]


def test_policy_with_wrong_shape_is_refused():
    with pytest.raises(ValueError):
        chase(lambda obs, p: np.zeros((1, 2)), LAYOUT, ChaseConfig(n_episodes=3, steps=2))


def test_actions_of_straight_flee_are_full_steps():
    obs = LAYOUT.render(np.array([[20.0, 20.0]]))
    p = LAYOUT.render(np.array([[25.0, 20.0]]))
    a = StraightFlee()(obs, p)
    assert np.allclose(a, [[-MAX_STEP, 0.0]], atol=0.05)
