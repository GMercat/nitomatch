"""The ball's path out of what the network saw, on synthetic sightings (no model)."""

import numpy as np

from nitomatch.sports.futnet.ball import FUTNET_WEIGHTS, LAG, WEIGHTS, follow, framings, lag_of, merge

W = 1280


def arc(n: int = 30):
    """A ball crossing the picture, up then down."""
    return [(200 + 14 * f, 400 - 20 * f + 0.6 * f * f) for f in range(n)]


def test_the_two_parts_cover_the_picture_and_stay_inside_it():
    for width, height in ((1280, 720), (1920, 1080), (640, 480)):
        left, right = framings(width, height)
        for x, y, w, h in (left, right):
            assert x >= 0 and y >= 0 and x + w <= width and y + h <= height
            assert w % 2 == 0 and h % 2 == 0
        assert left[0] == 0 and right[0] + right[2] == width and left[2] > right[0]


def test_two_framings_that_see_the_same_thing_count_once():
    a = np.array([(100.0, 50.0, 1), (0.0, 0.0, 0)])
    b = np.array([(104.0, 52.0, 1), (700.0, 300.0, 1)])
    first, second = merge([a, b], W)
    assert first == [(102.0, 51.0, 2)]
    assert second == [(700.0, 300.0, 1)]


def test_a_flying_ball_is_followed_and_its_holes_are_filled():
    truth = arc()
    seen = [[(x, y, 1)] if f % 7 not in (3, 4) else [] for f, (x, y) in enumerate(truth)]
    path = follow(seen, W, lag=0)
    assert (path[:, 2] > 0).all()
    assert (path[3, 2], path[2, 2]) == (2, 1)
    assert np.abs(path[:, :2] - truth).max() < 12


def test_a_still_thing_is_not_the_ball():
    lamp = [[(900.0 + f % 3, 40.0, 2)] for f in range(60)]
    assert not follow(lamp, W, lag=0)[:, 2].any()
    both = [[(x, y, 1), *lamp[f]] for f, (x, y) in enumerate(arc())]
    path = follow(both, W, lag=0)
    assert np.abs(path[:, :2] - arc()).max() < 1


def test_a_lone_sighting_is_not_a_path():
    seen = [[] for _ in range(30)]
    seen[10] = [(500.0, 300.0, 2)]
    assert not follow(seen, W, lag=0)[:, 2].any()


def test_a_surer_path_keeps_its_frames_and_the_other_gets_the_rest():
    truth = arc(40)
    seen = [[(x, y, 2)] if f < 20 else [] for f, (x, y) in enumerate(truth)]
    for f in range(10, 40):  # something else moving, seen by one framing only
        seen[f] = seen[f] + [(1000.0 - 8 * f, 600.0, 1)]
    path = follow(seen, W, lag=0)
    assert np.abs(path[:20, :2] - truth[:20]).max() < 1
    assert np.allclose(path[25, :2], (800.0, 600.0))


def test_a_sighting_is_where_the_ball_is_half_a_frame_later():
    truth = np.array(arc())
    path = follow([[(x, y, 1)] for x, y in truth], W, lag=LAG)
    assert np.allclose(path[1:, :2], (truth[1:] + truth[:-1]) / 2, atol=1e-3)


def test_only_the_beach_volleyball_weights_run_ahead_of_the_picture():
    assert (lag_of(WEIGHTS), lag_of(FUTNET_WEIGHTS)) == (LAG, 0.0)


def test_a_path_that_jumps_about_is_not_the_ball():
    jumps = [[(400.0 + 8 * f + 20 * (f % 2), 300.0 + 20 * (f % 3), 2)] for f in range(30)]
    assert not follow(jumps, W)[:, 2].any()
