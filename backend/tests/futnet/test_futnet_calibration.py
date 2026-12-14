"""Calibration on synthetic cameras: a known phone films a known futnet court, the fit must find it again."""

import numpy as np
import pytest

from nitomatch.sports.futnet.court import COURTS, DOUBLES, SINGLES, TRIPLES, Court
from nitomatch.sports.futnet.floor import fit_floor
from nitomatch.sports.futnet.lens import CameraModel, KnownPoint, LinePoints, fit, lens_terms, look_at

W, H = 1920, 1080
# behind an end line, off to the right, at head height: how a match is often filmed
PHONE = (11.0, -6.0, 1.8)
NEAR_HALF = ("corner_a_left", "corner_a_right", "net_foot_left", "net_foot_right")


def phone(court: Court, position=PHONE, k1: float = -0.05) -> CameraModel:
    rotation, translation = look_at(position, (court.width / 3, 0.55 * court.length, 0.0))
    return CameraModel(W, H, 0.75, k1, 0.0, rotation, translation)


def in_image(pixels):
    return (
        np.isfinite(pixels).all(axis=1)
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] < W)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < H)
    )


def film(camera: CameraModel, court: Court, marks=None, lines=None, noise: float = 0.0, seed: int = 0):
    """What a careful user would click: the marks asked for (None: those in the picture; a mark asked for may
    be outside it) and points along the visible lines asked for (None: all of them)."""
    rng = np.random.default_rng(seed)
    points, along = [], []
    for name, where in court.marks().items():
        pixel = camera.to_image([where])[0]
        wanted = in_image(pixel[None])[0] if marks is None else name in marks
        if wanted:
            points.append(KnownPoint(name, where, tuple(pixel + rng.normal(0, noise, 2))))
    for name, (start, end) in court.lines().items():
        if lines is not None and name not in lines:
            continue
        u = np.linspace(0, 1, 10)[:, None]
        pixels = camera.to_image(np.array(start) + u * (np.array(end) - np.array(start)))
        pixels = pixels[in_image(pixels)]
        if len(pixels) >= 2:
            along.append(LinePoints(name, start, end, [tuple(p + rng.normal(0, noise, 2)) for p in pixels]))
    return points, along


def floor_error(model, truth: CameraModel, court: Court) -> np.ndarray:
    """Metres between where the fit and the truth put each visible point of a 0.5 m grid on the court."""
    grid = np.array(
        [(x, y) for x in np.arange(0, court.width + 0.01, 0.5) for y in np.arange(0, court.length + 0.01, 0.5)]
    )
    pixels = truth.to_image(grid)
    seen = in_image(pixels)
    return np.linalg.norm(model.to_ground(pixels[seen]) - grid[seen], axis=1)


def test_the_court_marks_follow_the_rules():
    assert (DOUBLES.length, DOUBLES.width, DOUBLES.net_height) == (12.8, 9.0, 1.10)
    assert (SINGLES.length, SINGLES.width) == (12.8, 9.0)
    assert (TRIPLES.length, TRIPLES.width) == (18.0, 9.0)
    assert set(COURTS) == {"singles", "doubles", "triples"}
    assert DOUBLES.marks()["net_right"] == (9.0, 6.4, 1.10)
    assert TRIPLES.marks()["net_foot_left"] == (0.0, 9.0, 0.0)
    assert SINGLES.marks()["middle_b"] == (4.5, 12.8, 0.0)
    assert "middle_line" in SINGLES.lines() and "middle_line" not in DOUBLES.lines()


@pytest.mark.parametrize("court", [SINGLES, DOUBLES, TRIPLES], ids=["singles", "doubles", "triples"])
def test_a_phone_behind_the_end_line_is_found_again(court):
    truth = phone(court, k1=0.0)
    points, lines = film(truth, court)
    result = fit(points, lines, W, H)
    assert result.model.focal == pytest.approx(0.75, abs=1e-3)
    assert np.linalg.norm(result.model.position() - PHONE) < 0.01
    assert floor_error(result.model, truth, court).max() < 0.005


def test_long_lines_let_the_lens_be_fitted():
    truth = phone(DOUBLES)
    points, lines = film(truth, DOUBLES)
    assert lens_terms(lines, W, H) == 1
    assert fit(points, lines, W, H).model.k1 == pytest.approx(-0.05, abs=1e-3)


def test_the_near_half_alone_places_the_camera():
    """Behind the net the far half is hard to click: the near corners and the points under the net are enough,
    with the top of the net."""
    truth = phone(DOUBLES, k1=0.0)
    points, _ = film(truth, DOUBLES, NEAR_HALF + ("net_left", "net_right"))
    model = fit(points, [], W, H).model
    assert floor_error(model, truth, DOUBLES).max() < 0.02


def test_careful_clicks_place_the_floor():
    truth = phone(DOUBLES)
    worst = []
    for seed in range(4):
        points, lines = film(truth, DOUBLES, noise=1.5, seed=seed)
        worst.append(np.percentile(floor_error(fit(points, lines, W, H).model, truth, DOUBLES), 95))
    assert np.median(worst) < 0.20


def test_marks_that_cannot_place_the_camera_are_refused():
    truth = phone(DOUBLES)
    points, _ = film(truth, DOUBLES, NEAR_HALF[:3] + ("net_left", "net_right"))
    with pytest.raises(ValueError, match="at least 4"):
        fit(points, [], W, H)
    with pytest.raises(ValueError, match="at least 4"):
        fit_floor(points)


def test_the_floor_alone_is_mapped_from_four_marks():
    truth = phone(DOUBLES, k1=0.0)
    points, _ = film(truth, DOUBLES, NEAR_HALF + ("net_left",))
    floor = fit_floor(points)
    assert floor_error(floor, truth, DOUBLES).max() < 0.005
    grid = np.array([(1.0, 1.0), (8.0, 11.0)])
    assert np.allclose(floor.to_image(grid), truth.to_image(grid), atol=0.1)


def test_the_floor_keeps_the_marks_of_a_court_off_the_official_sizes():
    """A court 9 m deep a half, taken for a 6.4 m one: the camera cannot agree with it, the floor keeps every
    mark in its official place."""
    set_up = Court(length=18.0)
    truth = phone(set_up, k1=0.0)
    seen = [truth.to_image([set_up.marks()[name]])[0] for name in NEAR_HALF]
    points = [KnownPoint(name, DOUBLES.marks()[name], tuple(p)) for name, p in zip(NEAR_HALF, seen)]
    floor = fit_floor(points)
    assert np.allclose(floor.to_ground(seen), [DOUBLES.marks()[name][:2] for name in NEAR_HALF], atol=1e-6)


def test_marks_no_camera_agrees_with_are_refused_but_map_the_floor():
    """Marks of a half court set up for a match, deeper than the official 6.4 m: the camera fit walks away."""
    pixels = [(258, 372), (623, 429), (950, 378), (630, 348)]  # in a 1280 x 720 picture
    points = [KnownPoint(name, DOUBLES.marks()[name], p) for name, p in zip(NEAR_HALF[:2], pixels)]
    points += [KnownPoint(name, DOUBLES.marks()[name], p) for name, p in zip(NEAR_HALF[:1:-1], pixels[2:])]
    with pytest.raises(ValueError, match="no camera agrees"):
        fit(points, [], 1280, 720)
    floor = fit_floor(points)
    assert np.allclose(floor.to_image([p.xyz[:2] for p in points]), pixels, atol=1e-6)


def test_above_the_horizon_is_nowhere_on_the_floor():
    truth = phone(DOUBLES, k1=0.0)
    points, _ = film(truth, DOUBLES, NEAR_HALF)
    assert np.isnan(fit_floor(points).to_ground([(W / 2, 0.0)])).all()
