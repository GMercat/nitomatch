import json

import numpy as np
import pytest

from nitobad.detect import Detection
from nitomatch.sports.futnet import analyse
from nitomatch.sports.futnet.contacts import Contact
from nitomatch.sports.futnet.court import DOUBLES
from nitomatch.sports.futnet.floor import Floor, fit_floor


def someone(x=0.0):
    return Detection(bbox=np.array([x, 0, x + 10, 40.0]), conf=0.9, kpts=np.zeros((17, 3)), court=np.array([x, 1.0]))


def marks_file(tmp_path, data):
    file = tmp_path / "calibration.json"
    file.write_text(json.dumps(data))
    return file


def test_marks_from_two_lists_scaled_to_the_video(tmp_path):
    names = ["corner_a_left", "corner_a_right", "net_foot_right", "net_foot_left"]
    pixels = [[100, 400], [500, 400], [450, 200], [150, 200]]
    data = {"picture_px": [640, 360], "half_court_px_order": names, "half_court_px": pixels}
    points = analyse.load_marks(marks_file(tmp_path, data), DOUBLES, 1280, 720)
    assert [p.name for p in points] == names
    assert points[0].pixel == (200, 800)
    np.testing.assert_allclose(fit_floor(points).to_ground([(1000, 800)]), [[9, 0]], atol=1e-6)


def test_an_unknown_mark_is_refused(tmp_path):
    with pytest.raises(ValueError, match="pole"):
        analyse.load_marks(marks_file(tmp_path, {"marks": {"pole": [1, 2]}}), DOUBLES, 1280, 720)


def test_tracked_keeps_each_player_in_their_place():
    a, b = someone(), someone(20)
    players = analyse.tracked([[a, b], [b]], np.array([[1, -1], [0, 0]]))
    assert players[0][0] is b and players[0][1] is a
    assert players[1][0] is None and players[1][1] is b


def test_a_touch_is_named_after_the_players_number(monkeypatch):
    there = someone()
    monkeypatch.setattr(analyse, "find_contacts", lambda *a, **k: [Contact(0, 1, 2, "touch", player=0)])
    out = analyse.contacts_of(np.zeros((1, 3)), 1280, [[None, there]], None, DOUBLES, 30)
    assert out[0].player == 1


FLOOR = Floor(np.array([[50.0, 0, 100], [0, 20.0, 200], [0, 0, 1]]))


def test_results_are_json_with_one_line_per_player():
    players = [[someone(), None, someone(3), None]]
    found = analyse.results(
        "v.mp4", 30.0, "doubles", players, np.zeros((1, 3)), [Contact(0, 1, 2, "turn")], FLOOR, (1280, 720)
    )
    assert [p["side"] for p in found["players"]] == ["A", "A", "B", "B"]
    assert found["players"][1]["court"] == [None]
    assert found["contacts"][0]["kind"] == "turn"
    json.dumps(found)
