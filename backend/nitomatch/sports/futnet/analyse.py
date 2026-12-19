"""Analyse a futnet video from end to end: court marks, players, ball, contacts.

    python -m nitomatch.sports.futnet.analyse VIDEO --calibration FILE.json --out FOLDER [--overlay]

FILE.json gives the pixels of at least four marks of the floor (court.py), either
    {"picture_px": [w, h], "marks": {"corner_a_left": [x, y], ...}}
or, the names and the pixels in two lists of the same order, "half_court_px_order" and "half_court_px".

FOLDER receives results.json and, with --overlay, overlay.mp4 to look at what was found. The players detected are
kept in detections.pkl (the long step): a second run on the same video reads them back. Results hold places and
pictures of real people: they stay out of the repository.
"""

import argparse
import json
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np

from .contacts import find_contacts
from .court import COURTS, Court
from .floor import Floor, fit_floor
from .lens import KnownPoint

PLAYERS_PER_SIDE = {"singles": 1, "doubles": 2, "triples": 3}


def load_marks(source: Path | dict, court: Court, width: int, height: int) -> list[KnownPoint]:
    """The clicked marks of `source` (a JSON file or what it holds), in the pixels of a width x height picture."""
    data = source if isinstance(source, dict) else json.loads(Path(source).read_text(encoding="utf-8"))
    clicked = data.get("marks") or dict(zip(data.get("half_court_px_order", []), data.get("half_court_px", [])))
    known = court.marks()
    unknown = sorted(set(clicked) - set(known))
    if unknown:
        raise ValueError(f"unknown marks: {', '.join(unknown)} (known: {', '.join(known)})")
    seen_on = data.get("picture_px", [width, height])
    scale = np.array([width / seen_on[0], height / seen_on[1]])
    return [KnownPoint(name, known[name], tuple(np.multiply(px, scale).tolist())) for name, px in clicked.items()]


def tracked(detections: list, assign: np.ndarray) -> list[list]:
    """Frame by frame, the detections of the players followed, in the players' order (None: not seen)."""
    return [[detections[f][i] if i >= 0 else None for i in assign[:, f]] for f in range(assign.shape[1])]


def contacts_of(path: np.ndarray, width: int, players: list, floor: Floor, court: Court, fps: float) -> list:
    """find_contacts among the players seen, each touch named by the player's number in `players`."""
    present = [[d for d in frame if d is not None] for frame in players]
    out = find_contacts(path, width, players=present, floor=floor, court=court, fps=fps)
    for contact in out:
        if contact.player is not None:
            there = present[contact.frame][contact.player]
            contact.player = next(i for i, d in enumerate(players[contact.frame]) if d is there)
    return out


def court_lines(court: Court) -> list:
    """The lines drawn over the picture and the plan, on the floor: ((x, y), (x, y)) in metres. The net's foot
    is one of them."""
    w, ln, net = court.width, court.length, court.net_y
    lines = [((0, 0), (w, 0)), ((w, 0), (w, ln)), ((w, ln), (0, ln)), ((0, ln), (0, 0)), ((0, net), (w, net))]
    if court.middle_line:
        lines.append(((w / 2, 0), (w / 2, ln)))
    return lines


def results(
    video: str, fps: float, fmt: str, players: list, path: np.ndarray, contacts: list, floor: Floor, size: tuple
) -> dict:
    """What results.json holds. `size`: the picture's (width, height), in whose pixels the boxes, ball and lines
    are."""
    court = COURTS[fmt]
    per_side = PLAYERS_PER_SIDE[fmt]
    count = len(players[0]) if players else 0
    return {
        "video": video,
        "fps": fps,
        "frames": len(players),
        "format": fmt,
        "size": [int(v) for v in size],
        "court": {"width": court.width, "length": court.length, "net_y": court.net_y},
        "court_lines": [[list(a), list(b)] for a, b in court_lines(court)],
        "picture_lines": [
            np.round(ends, 1).tolist()
            for ends in (floor.to_image(line) for line in court_lines(court))
            if np.isfinite(ends).all()
        ],
        "players": [
            {
                "side": "A" if p < per_side else "B",
                "court": [
                    None if frame[p] is None else [round(float(v), 2) for v in frame[p].court] for frame in players
                ],
                "boxes": [None if frame[p] is None else [round(float(v)) for v in frame[p].bbox] for frame in players],
            }
            for p in range(count)
        ],
        "ball": [[round(float(x), 1), round(float(y), 1), int(v)] for x, y, v in path],
        "contacts": [
            {
                "frame": c.frame,
                "time_s": round(c.frame / fps, 2),
                "kind": c.kind,
                "x": round(c.x, 1),
                "y": round(c.y, 1),
                "player": c.player,
                "court": None if c.court is None else [round(v, 2) for v in c.court],
            }
            for c in contacts
        ],
    }


PLAYERS_SHARE, BALL_SHARE = 0.8, 0.18  # of the time an analysis takes, as measured on one match without GPU


def _progress(share: float) -> None:
    """A line the application reads (app.py)."""
    print(f"progress {share:.3f}", flush=True)


def _detect_players(video: Path, floor: Floor, court: Court, meta: dict, cache: Path, settings) -> list:
    from .players import PlayerDetector

    key = [str(video.resolve()), video.stat().st_size, floor.matrix.round(6).tolist(), court, settings]
    if cache.exists():
        saved = pickle.loads(cache.read_bytes())  # written by a previous run of this program in this folder
        if saved["key"] == key:
            print(f"players: read back from {cache}", flush=True)
            return saved["detections"]
    import cv2

    total = max(1, meta["n_frames"])
    detector = PlayerDetector(floor, court, meta["width"], meta["height"], settings)
    capture = cv2.VideoCapture(str(video))
    detections, began = [], time.time()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        detections.append(detector.detect(frame))
        if len(detections) % 50 == 0:
            rate = (time.time() - began) / len(detections)
            print(f"players: {len(detections)} frames, {rate:.2f} s each", flush=True)
            _progress(PLAYERS_SHARE * min(1.0, len(detections) / total))
    capture.release()
    cache.write_bytes(pickle.dumps({"key": key, "detections": detections}))
    return detections


def _overlay(video: Path, out: Path, floor: Floor, court: Court, players: list, path, contacts, fps: float) -> None:
    import cv2

    from nitobad.video import ffmpeg_bin

    capture = cv2.VideoCapture(str(video))
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    command = [ffmpeg_bin(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}"]
    command += ["-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    lines = court_lines(court)
    for f in range(len(players)):
        ok, frame = capture.read()
        if not ok:
            break
        for line in lines:
            ends = floor.to_image(line)
            if np.isfinite(ends).all():
                cv2.line(frame, *[tuple(int(v) for v in p) for p in ends], (0, 0, 255), 1, cv2.LINE_AA)
        for p, d in enumerate(players[f]):
            if d is None:
                continue
            x0, y0, x1, y1 = (int(v) for v in d.bbox)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 1)
            cv2.putText(frame, str(p + 1), (x0, y0 - 4), 0, 0.7, (0, 255, 0), 2)
        if path[f, 2]:
            cv2.circle(frame, (int(path[f, 0]), int(path[f, 1])), 7, (0, 255, 255), 2)
        for c in contacts:
            if 0 <= f - c.frame < fps / 2:
                who = "" if c.player is None else f" {c.player + 1}"
                cv2.putText(frame, c.kind + who, (int(c.x), int(c.y) - 12), 0, 0.8, (255, 0, 255), 2)
        encoder.stdin.write(frame.tobytes())
    capture.release()
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg could not write the overlay")


def analyse(video: Path, calibration: Path, out: Path, fmt: str = "doubles", overlay: bool = False, settings=None):
    from nitobad.video import probe

    from . import ball
    from .players import DetectorSettings, follow

    meta = probe(video)
    court = COURTS[fmt]
    floor = fit_floor(load_marks(calibration, court, meta["width"], meta["height"]))
    out.mkdir(parents=True, exist_ok=True)
    fps = float(meta["fps"])

    detections = _detect_players(video, floor, court, meta, out / "detections.pkl", settings or DetectorSettings())
    try:
        players = tracked(detections, follow(detections, court, PLAYERS_PER_SIDE[fmt], fps))
    except ValueError as exc:
        print(f"players: not followed ({exc})", flush=True)
        players = [[] for _ in detections]

    print("ball: looking for it", flush=True)
    weights = ball.default_weights()
    _progress(PLAYERS_SHARE)
    seen = ball.detect(video, weights, lambda f: _progress(PLAYERS_SHARE + BALL_SHARE * f))
    path = ball.follow(seen, meta["width"], fps, ball.lag_of(weights))
    frames = min(len(path), len(players))
    path, players = path[:frames], players[:frames]

    contacts = contacts_of(path, meta["width"], players, floor, court, fps)
    size = (meta["width"], meta["height"])
    found = results(video.name, fps, fmt, players, path, contacts, floor, size)
    (out / "results.json").write_text(json.dumps(found), encoding="utf-8")
    if overlay:
        _overlay(video, out / "overlay.mp4", floor, court, players, path, contacts, fps)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--format", choices=list(PLAYERS_PER_SIDE), default="doubles")
    parser.add_argument("--overlay", action="store_true", help="also write overlay.mp4")
    args = parser.parse_args()
    began = time.time()
    found = analyse(args.video, args.calibration, args.out, args.format, args.overlay)
    seen = [sum(c is not None for c in p["court"]) / max(1, found["frames"]) for p in found["players"]]
    kinds = [c["kind"] for c in found["contacts"]]
    print(f"{found['frames']} frames in {time.time() - began:.0f} s")
    print("players seen: " + (", ".join(f"{s:.0%}" for s in seen) or "none followed"))
    print(f"ball seen: {sum(v == 1 for *_, v in found['ball']) / max(1, found['frames']):.0%}")
    print("contacts: " + ", ".join(f"{kinds.count(k)} {k}" for k in ("touch", "bounce", "turn")))


if __name__ == "__main__":
    main()
