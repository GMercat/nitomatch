"""Who is a player, where to look for them and how they are followed, on synthetic detections (no model)."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from nitobad import device
from nitobad.detect import Detection
from nitomatch.sports.futnet import players
from nitomatch.sports.futnet.court import DOUBLES, TRIPLES
from nitomatch.sports.futnet.lens import CameraModel, look_at
from nitomatch.sports.futnet.players import PlayerDetector, follow, is_on_court, merge_boxes, zones

W, H = 1280, 720


def camera(position=(11.0, -6.0, 1.8)) -> CameraModel:
    rotation, translation = look_at(position, (3.0, 7.0, 0.0))
    return CameraModel(W, H, 0.75, 0.0, 0.0, rotation, translation)


def person(x: float, y: float, conf: float = 0.8) -> Detection:
    """Someone standing at (x, y) on the court; the box only has to differ from the others'."""
    box = np.array([100 * x, 100 * y, 100 * x + 40, 100 * y + 90], float)
    return Detection(bbox=box, conf=conf, kpts=np.zeros((17, 3), np.float32), court=np.array([x, y], float))


def test_players_are_told_from_the_people_around():
    assert is_on_court((4.5, 3.0), DOUBLES)
    assert is_on_court((4.5, -3.0), DOUBLES)  # serving, behind the end line
    assert is_on_court((-1.0, 2.0), DOUBLES)  # chasing a ball past the sideline
    assert not is_on_court((4.5, -5.0), DOUBLES)  # the hall behind the server
    assert not is_on_court((-0.2, 6.4), DOUBLES)  # the referees, by each pole
    assert not is_on_court((9.8, 6.3), DOUBLES)
    assert is_on_court((-0.2, 9.0), TRIPLES) is False  # the net of a triples court is at 9 m
    assert is_on_court((-0.2, 6.4), TRIPLES)
    assert not is_on_court((np.nan, 3.0), DOUBLES)


def test_each_half_court_gets_its_own_zone():
    view = camera()
    near, far = zones(view, DOUBLES, W, H)
    for zone, y in ((near, 3.0), (far, 10.0)):
        foot, head = view.to_image([(4.5, y, 0.0), (4.5, y, 1.9)])
        for u, v in (foot, head):
            if 0 <= u < W and 0 <= v < H:
                assert zone[0] <= u <= zone[2] and zone[1] <= v <= zone[3]
        assert 0 <= zone[0] < zone[2] <= W and 0 <= zone[1] < zone[3] <= H
    assert (far[2] - far[0]) * (far[3] - far[1]) < (near[2] - near[0]) * (near[3] - near[1])


def test_a_person_seen_by_two_zones_is_kept_once():
    boxes = [(10, 10, 50, 110), (12, 11, 52, 112), (200, 10, 240, 110)]
    assert merge_boxes(boxes, [0.4, 0.9, 0.5]) == [1, 2]


def test_four_players_are_followed_through_jumps_of_a_far_foot():
    """A far player's place jumps by metres from one frame to the next: the same person is kept."""
    frames = []
    for f in range(90):
        far = 9.5 if f % 2 else 12.5
        frames.append([person(2.0, 2.0), person(7.0, 2.5), person(2.0, far), person(7.0, 10.0)])
    assign = follow(frames, DOUBLES, 2, 30.0)
    assert (assign >= 0).all()
    assert len({tuple(assign[:, f]) for f in range(90)}) == 1


def test_no_frame_with_everybody_is_said():
    frames = [[person(2.0, 2.0), person(7.0, 2.5)] for _ in range(30)]
    with pytest.raises(ValueError, match="every player"):
        follow(frames, DOUBLES, 2, 30.0)


def test_the_models_are_asked_for_in_the_words_of_the_engine(monkeypatch, tmp_path):
    """Built with stand-ins for Ultralytics (not installed in CI): the engine's device helpers must still be there."""
    fake = SimpleNamespace(YOLO=lambda path: path)
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    monkeypatch.setitem(sys.modules, "ultralytics.utils", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "ultralytics.utils.downloads", SimpleNamespace(attempt_download_asset=lambda path: path)
    )
    monkeypatch.setitem(sys.modules, "ultralytics.cfg", SimpleNamespace(DEFAULT_CFG_DICT={"quantize": None}))
    monkeypatch.setattr(device, "current", lambda: device.Device("cuda:0", "a card"))
    monkeypatch.setattr(players, "MODELS_DIR", tmp_path)
    built = PlayerDetector(camera(), DOUBLES, W, H)
    assert built.options == {"device": 0, "verbose": False, "quantize": 16}
