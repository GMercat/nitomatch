"""The ball labelling page: what it keeps and what it refuses (no video, no model)."""

import json
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager

import pytest

from nitomatch.sports.futnet.annotate import Labels, make_server


def test_labels_are_kept_in_tracknets_csv_and_read_back(tmp_path):
    file = tmp_path / "clip_ball.csv"
    labels = Labels(file, 10, 1280, 720)
    labels.set(3, 1, 100.4, 50.6)
    labels.set(1, 0, 500, 500)
    labels.set(5, 1, 7, 8)
    labels.set(5, None)
    assert file.read_text(encoding="utf-8").splitlines() == ["Frame,Visibility,X,Y", "1,0,0,0", "3,1,100,51"]
    assert Labels(file, 10, 1280, 720).items == {1: (0, 0, 0), 3: (1, 100, 51)}


@pytest.mark.parametrize("args", [(10, 1, 5, 5), (-1, 0), (0, 2, 5, 5), (0, 1, 1280, 5), (0, 1, float("nan"), 5)])
def test_a_label_that_makes_no_sense_is_refused(tmp_path, args):
    labels = Labels(tmp_path / "clip_ball.csv", 10, 1280, 720)
    with pytest.raises(ValueError):
        labels.set(*args)
    assert not labels.items


@contextmanager
def serving(tmp_path):
    labels = Labels(tmp_path / "clip_ball.csv", 2, 1280, 720)
    server = make_server([b"first", b"second"], labels, {1: (3, 4)}, 30.0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", labels
    finally:
        server.shutdown()
        server.server_close()


def post(url: str, body: dict, kind: str = "application/json", **headers):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": kind, **headers})
    with urllib.request.urlopen(request, timeout=5) as response:
        return response.status


def test_the_page_gets_its_frames_and_saves_a_click(tmp_path):
    with serving(tmp_path) as (url, labels):
        with urllib.request.urlopen(f"{url}/frame/1.jpg", timeout=5) as response:
            assert response.read() == b"second"
        with urllib.request.urlopen(f"{url}/state", timeout=5) as response:
            state = json.load(response)
        assert (state["frames"], state["guesses"]) == (2, {"1": [3, 4]})
        assert post(f"{url}/label", {"frame": 1, "visibility": 1, "x": 10, "y": 20}) == 200
        assert labels.items == {1: (1, 10, 20)}


def test_another_site_cannot_write_labels_or_read_pictures(tmp_path):
    with serving(tmp_path) as (url, labels):
        click = {"frame": 0, "visibility": 0}
        for call in (
            lambda: post(f"{url}/label", click, kind="text/plain"),
            lambda: post(f"{url}/label", click, Host="elsewhere.example"),
            lambda: urllib.request.urlopen(urllib.request.Request(f"{url}/frame/0.jpg", headers={"Host": "a.b"})),
            lambda: urllib.request.urlopen(f"{url}/frame/2.jpg", timeout=5),
        ):
            with pytest.raises(urllib.error.HTTPError):
                call()
        assert not labels.items
