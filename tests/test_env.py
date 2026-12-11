import numpy as np
import pytest

from jepa_maze_lab.data import CollectConfig, Trajectories, collect, crossed
from jepa_maze_lab.env import MAX_STEP, Layout, clip_action

LAYOUT = Layout()


def small(**kw) -> CollectConfig:
    return CollectConfig(**{"n_transitions": 90 * 400, "seed": 3, **kw})


def _crossings_outside_door(layout: Layout, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """True where the straight move a -> b goes from one side of the wall to the other
    at a height outside the door: a wall traversal."""
    side_a = np.sign(a[..., 0] - layout.wall_x)
    side_b = np.sign(b[..., 0] - layout.wall_x)
    switch = side_a * side_b < 0
    t = (layout.wall_x - a[..., 0]) / np.where(switch, b[..., 0] - a[..., 0], 1.0)
    y = a[..., 1] + t * (b[..., 1] - a[..., 1])
    return switch & ~((y > layout.door_low) & (y < layout.door_high))


# Dynamics


def test_free_move_is_the_action():
    pos = np.array([[15.0, 40.0]])
    act = np.array([[1.0, -2.0]])
    np.testing.assert_allclose(LAYOUT.step(pos, act), pos + act)


def test_action_norm_is_clipped():
    act = clip_action(np.array([[10.0, 0.0], [1.0, 1.0]]))
    np.testing.assert_allclose(np.linalg.norm(act, axis=-1), [MAX_STEP, np.sqrt(2)])


def test_move_into_central_wall_stops_at_wall():
    # Left of the wall, far from the door, pushing right: stop on the wall face.
    pos = np.array([[29.5, 40.0]])
    nxt = LAYOUT.step(pos, np.array([[2.4, 0.0]]))
    assert nxt[0, 0] == pytest.approx(LAYOUT.wall_left, abs=1e-3)
    assert nxt[0, 0] < LAYOUT.wall_left
    assert nxt[0, 1] == pytest.approx(40.0)


def test_move_into_border_stops_at_border():
    lo, hi = LAYOUT.free_box
    nxt = LAYOUT.step(np.array([[10.0, hi - 0.5]]), np.array([[0.0, 2.0]]))
    assert nxt[0, 1] == pytest.approx(hi, abs=1e-3) and nxt[0, 1] <= hi


def test_agent_passes_through_the_door():
    pos = np.array([[LAYOUT.wall_left - 1.0, float(LAYOUT.door_y)]])
    for _ in range(3):
        pos = LAYOUT.step(pos, np.array([[2.0, 0.0]]))
    assert pos[0, 0] > LAYOUT.wall_right


def test_agent_at_wall_can_move_away_and_along():
    pos = LAYOUT.step(np.array([[29.5, 40.0]]), np.array([[2.4, 0.0]]))
    back = LAYOUT.step(pos, np.array([[-1.0, 0.0]]))
    along = LAYOUT.step(pos, np.array([[0.0, 1.0]]))
    assert back[0, 0] == pytest.approx(pos[0, 0] - 1.0)
    assert along[0, 1] == pytest.approx(pos[0, 1] + 1.0)


@pytest.mark.parametrize("layout", [Layout(), Layout(door_y=40, door_width=5), Layout(wall_x=24, door_y=30)])
def test_random_moves_never_traverse_a_wall(layout):
    """Many random moves, aimed at the walls and the door corners: no position ends up
    inside a wall, outside the arena, or on the other side of the wall without the door."""
    rng = np.random.default_rng(0)
    pos = layout.sample_free(rng, 20_000)
    for _ in range(60):
        act = rng.uniform(-MAX_STEP, MAX_STEP, pos.shape)
        nxt = layout.step(pos, act)
        assert layout.is_free(nxt).all()
        assert layout.is_free(nxt.astype(np.float32)).all()
        # Off the doorway, a stored position is strictly on one side of the wall.
        in_band = layout.room(nxt.astype(np.float32)) == 0
        assert ((nxt[in_band, 1] > layout.door_low) & (nxt[in_band, 1] < layout.door_high)).all()
        assert not _crossings_outside_door(layout, pos, nxt).any()
        pos = nxt


def test_grazing_move_stays_off_the_wall_face():
    # Regression: the backoff was measured along the move, so a nearly parallel push
    # left the agent 1e-6 px from the face, which float32 rounded onto the face.
    pos = np.array([[LAYOUT.wall_left - 0.01, 40.0]])
    nxt = LAYOUT.step(pos, np.array([[0.02, 2.4]])).astype(np.float32)
    assert nxt[0, 0] < LAYOUT.wall_left
    assert LAYOUT.room(nxt)[0] == -1


def test_door_corner_cannot_be_cut():
    # From just below the door's lower corner, aim diagonally across the wall corner.
    corner = np.array([LAYOUT.wall_left, LAYOUT.door_low])
    pos = (corner + [-0.3, -0.3])[None]
    nxt = LAYOUT.step(pos, np.array([[2.0, 1.0]]))
    assert LAYOUT.is_free(nxt).all()
    assert nxt[0, 0] <= LAYOUT.wall_left + 1e-9 or nxt[0, 1] >= LAYOUT.door_low - 1e-9


# Rendering


def test_render_shape_and_channels():
    pos = np.array([[[20.0, 30.0], [40.0, 50.0]]])
    obs = LAYOUT.render(pos)
    assert obs.shape == (1, 2, 2, 64, 64) and obs.dtype == np.uint8
    agent = obs[0, 0, 0]
    assert np.unravel_index(agent.argmax(), agent.shape) == (30, 20)  # (row, col) = (y, x)
    np.testing.assert_array_equal(obs[0, 1, 1], LAYOUT.wall_image())


def test_wall_image_has_a_door():
    walls = LAYOUT.wall_image()
    assert walls[40, LAYOUT.wall_x] == 255
    assert walls[LAYOUT.door_y, LAYOUT.wall_x] == 0
    assert (walls[:, LAYOUT.wall_x] == 0).sum() == LAYOUT.door_width + 2 * (LAYOUT.border - 1)


# Collection


def test_collection_is_deterministic_for_a_seed():
    a, b = collect(small()), collect(small())
    np.testing.assert_array_equal(a.positions, b.positions)
    np.testing.assert_array_equal(a.actions, b.actions)
    c = collect(small(seed=4))
    assert not np.array_equal(a.positions, c.positions)


def test_collection_shapes_and_consistency():
    t = collect(small())
    assert t.positions.shape == (400, 91, 2) and t.actions.shape == (400, 90, 2)
    assert np.linalg.norm(t.actions, axis=-1).max() <= MAX_STEP + 1e-5
    assert t.layout.is_free(t.positions).all()
    assert (t.layout.room(t.positions[:, 0]) != 0).all()  # every trajectory starts in a room
    # Replaying the stored actions gives back the stored positions.
    replay = t.layout.step(t.positions[:, :-1].astype(np.float64), t.actions)
    np.testing.assert_allclose(replay, t.positions[:, 1:], atol=1e-3)


def test_good_trajectories_travel_further_than_random_ones():
    t = collect(small(good_fraction=0.5))
    assert t.good.mean() == pytest.approx(0.5)
    reach = np.linalg.norm(t.positions - t.positions[:, :1], axis=-1).max(axis=1)
    assert reach[t.good].mean() > 1.5 * reach[~t.good].mean()


def test_confine_keeps_every_trajectory_in_its_room():
    t = collect(small(confine=True))
    rooms = t.layout.room(t.positions)
    assert (rooms == rooms[:, :1]).all()
    assert not crossed(t.layout, t.positions).any()
    assert collect(small()).crossed().any()


def test_default_data_crosses_the_door_as_often_as_pldm():
    # PLDM's generator plans 60 % of its trajectories through the doorway, and about a
    # third of the trajectories change rooms; plain von Mises walks barely reach 10 %.
    assert 0.25 < collect(small()).stats()["crossed_fraction"] < 0.45
    assert collect(small(door_fraction=0.0)).stats()["crossed_fraction"] < 0.15


def test_door_trajectories_are_good_ones():
    t = collect(small(good_fraction=0.0))
    assert t.stats()["crossed_fraction"] < 0.1  # no good trajectory, so none planned through the door
    with pytest.raises(ValueError):
        small(door_fraction=1.5)


def test_door_fraction_of_older_datasets_reads_as_zero():
    d = small().to_dict()
    del d["door_fraction"]
    assert CollectConfig.from_dict(d).door_fraction == 0.0
    assert CollectConfig.from_dict(small().to_dict()) == small()


def test_other_door_position_is_used():
    lay = Layout(door_y=45, door_width=5)
    t = collect(small(layout=lay))
    passes = t.positions[t.layout.room(t.positions) == 0]
    assert len(passes) and (np.abs(passes[:, 1] - 45) < 3).all()


def test_save_load_round_trip_and_sample(tmp_path):
    t = collect(small(n_transitions=90 * 20, layout=Layout(door_y=30)))
    t.save(tmp_path)
    u = Trajectories.load(tmp_path)
    assert u.config == t.config
    np.testing.assert_array_equal(u.positions, t.positions)
    batch = u.sample(np.random.default_rng(0), batch=5, length=17)
    assert batch["obs"].shape == (5, 17, 2, 64, 64)
    assert batch["actions"].shape == (5, 16, 2)
    assert u.stats()["transitions"] == 20 * 90
