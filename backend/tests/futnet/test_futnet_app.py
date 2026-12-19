import json
import sys
import time

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nitomatch.sports.futnet.api import build_router
from nitomatch.sports.futnet.app import App

MARKS = {
    "corner_a_left": [20, 200],
    "corner_a_right": [300, 200],
    "corner_b_right": [220, 80],
    "corner_b_left": [100, 80],
}
CLICKED = {"marks": MARKS, "size": [320, 240]}


@pytest.fixture
def app(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    out = cv2.VideoWriter(str(videos / "final.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(5):
        out.write(np.zeros((240, 320, 3), np.uint8))
    out.release()
    (tmp_path / "secret.mp4").write_bytes(b"x")
    return App(tmp_path / "data", [videos])


@pytest.fixture
def client(app):
    web = FastAPI()
    web.include_router(build_router(app))
    return TestClient(web)


def new_match(client, app, name="Final D2"):
    video = app.videos()[0]["path"]
    return client.post("/api/futnet/matches", json={"name": name, "video": video}).json()["id"]


def wait(job_of):
    for _ in range(200):
        if job_of().state != "running":
            return job_of()
        time.sleep(0.05)
    raise AssertionError("the job did not end")


def test_a_video_outside_the_folders_is_refused(client, app, tmp_path):
    reply = client.post("/api/futnet/matches", json={"video": str(tmp_path / "secret.mp4")})
    assert reply.status_code == 400
    assert client.get("/api/futnet/matches/..").status_code == 404


def test_a_match_is_marked_then_analysed(client, app, monkeypatch):
    match = new_match(client, app)
    url = f"/api/futnet/matches/{match}"
    assert match == "final-d2"
    assert new_match(client, app) == "final-d2-2"
    assert client.get(url).json()["status"] == "new"
    assert client.post(f"{url}/analyse").status_code == 400  # the court first
    assert client.get(f"{url}/frame?t=0").headers["content-type"] == "image/jpeg"
    assert client.get(f"{url}/frame?t=60").status_code == 200  # past the end: still a picture

    fitted = client.put(f"{url}/marks", json=CLICKED).json()
    assert max(fitted["errors"].values()) < 1 and len(fitted["lines"]) == 5
    assert client.get(url).json()["status"] == "ready"

    found = {"fps": 10, "frames": 2, "players": [{"court": [[1, 1], None]}], "ball": [[1, 1, 1], [0, 0, 0]],
             "contacts": [{"kind": "touch"}]}  # fmt: skip
    script = (
        "import pathlib, sys; print('progress 0.5'); print('hello');"
        f"pathlib.Path(sys.argv[1], 'results.json').write_text({json.dumps(json.dumps(found))})"
    )
    monkeypatch.setattr(app, "command", lambda m: [sys.executable, "-c", script, str(app.folder(m))])
    assert client.post(f"{url}/analyse").status_code == 200
    job = wait(lambda: app.jobs[match])
    assert job.state == "done" and list(job.log) == ["hello"]

    info = client.get(url).json()
    assert info["status"] == "analysed" and not info["stale"]
    assert info["summary"]["ball_seen"] == 0.5 and info["summary"]["contacts"]["touch"] == 1
    assert client.get(f"{url}/results").json() == found

    client.put(f"{url}/marks", json={**CLICKED, "marks": {**MARKS, "corner_a_left": [25, 200]}})
    assert client.get(url).json()["stale"]  # the results come from the former marks


def test_marks_that_cannot_place_the_court(client, app):
    url = f"/api/futnet/matches/{new_match(client, app)}"
    reply = client.post(f"{url}/fit", json={"marks": {"corner_a_left": [1, 1]}, "size": [320, 240]})
    assert reply.status_code == 400 and "4" in reply.json()["detail"]


def test_one_analysis_at_a_time_and_it_can_be_stopped(client, app, monkeypatch):
    first, second = new_match(client, app, "a"), new_match(client, app, "b")
    for match in (first, second):
        client.put(f"/api/futnet/matches/{match}/marks", json=CLICKED)
    monkeypatch.setattr(app, "command", lambda m: [sys.executable, "-c", "import time; time.sleep(30)"])
    assert client.post(f"/api/futnet/matches/{first}/analyse").status_code == 200
    assert client.post(f"/api/futnet/matches/{second}/analyse").status_code == 400
    assert client.delete(f"/api/futnet/matches/{first}").status_code == 400
    client.post(f"/api/futnet/matches/{first}/cancel")
    assert wait(lambda: app.jobs[first]).state == "cancelled"
    assert client.delete(f"/api/futnet/matches/{first}").status_code == 200
    assert app.videos()  # the video stays
