"""Touches and bounces on synthetic flights (no video, no model)."""

import numpy as np

from nitobad.detect import Detection
from nitomatch.sports.futnet.court import DOUBLES
from nitomatch.sports.futnet.contacts import Contact, _once, find_contacts

W = 1280


def flight(n: int, start, speed, gravity: float = 0.8):
    t = np.arange(n)[:, None]
    return np.array(start, float) + t * np.array(speed, float) + 0.5 * t**2 * np.array((0.0, gravity))


def path_of(*pieces, noise: float = 0.0):
    points = np.concatenate(pieces)
    points = points + np.random.default_rng(0).normal(0, noise, points.shape)
    return np.c_[points, np.ones(len(points))]


def standing(x: float, top: float, height: float = 120.0) -> Detection:
    box = np.array([x - 20, top, x + 20, top + height], float)
    keypoints = np.zeros((17, 3), np.float32)
    keypoints[0] = (x, top + 8, 0.9)  # head
    keypoints[15] = keypoints[16] = (x, top + height, 0.9)
    return Detection(bbox=box, conf=0.9, kpts=keypoints)


def bounce_then_header():
    fall = flight(20, (300, 150), (9, 2))
    rise = flight(20, fall[-1] + (9, -13), (9, -13))
    back = flight(20, rise[-1] + (-9, -6), (-9, -6))
    return path_of(fall, rise, back, noise=1.5), fall[-1], rise[-1]


def test_a_bounce_and_a_header_are_found_and_told_apart():
    path, ground, head = bounce_then_header()
    players = [[standing(head[0], head[1] - 8)] for _ in range(len(path))]
    contacts = find_contacts(path, W, players)
    assert [c.kind for c in contacts] == ["bounce", "touch"]
    assert abs(contacts[0].frame - 20) <= 2 and abs(contacts[1].frame - 40) <= 2
    assert np.hypot(contacts[0].x - ground[0], contacts[0].y - ground[1]) < 20
    assert contacts[1].player == 0


def test_a_bounce_gets_its_place_on_the_court():
    class Floor:
        def to_ground(self, pixels):
            return np.asarray(pixels, float) / 100

    path, ground, _ = bounce_then_header()
    bounce = find_contacts(path, W, floor=Floor())[0]
    assert np.allclose(bounce.court, ground / 100, atol=0.3)


def test_one_flight_has_no_contact_even_with_a_wrong_sighting():
    path = path_of(flight(40, (200, 400), (12, -14)), noise=1.5)
    path[17, :2] += (60, 40)
    assert find_contacts(path, W) == []


def test_a_contact_hidden_by_a_few_missing_frames_is_still_found():
    path, _, _ = bounce_then_header()
    path[18:23, 2] = 0
    contacts = find_contacts(path, W)
    assert contacts and abs(contacts[0].frame - 20) <= 3


def test_nothing_is_read_from_a_few_sightings():
    path = np.zeros((100, 3))
    path[10:15] = (500, 300, 1)
    assert find_contacts(path, W) == []


def test_a_contact_seen_twice_counts_once():
    seen = [
        Contact(20, 0, 0, "bounce"),
        Contact(23, 0, 0, "touch"),
        Contact(40, 0, 0, "touch"),
        Contact(46, 0, 0, "turn"),
    ]
    assert [(c.frame, c.kind) for c in _once(seen, 7)] == [(23, "touch"), (40, "touch")]


def test_a_rise_far_from_the_court_is_not_a_bounce():
    class Far:
        def to_ground(self, pixels):
            return np.asarray(pixels, float) / 10  # tens of metres away

    path, _, _ = bounce_then_header()
    assert find_contacts(path, W, floor=Far(), court=DOUBLES)[0].kind == "turn"
