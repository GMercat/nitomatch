"""The ball of a futnet match: looked for on zoomed parts of the picture, then followed.

The network is TrackNetV3 (nitobad.shuttle), with weights trained on futnet (finetune.py) if this computer has them,
else the beach volleyball weights. Given the whole picture scaled to
512 x 288, a futnet ball in a hall is a couple of pixels wide and often missed; on the left and right of the
picture, each read on its own and zoomed, it is found much more often. What both saw is put together.

A still thing that looks like a ball (a lamp, a basket, a spare ball on the floor) is found as often as the ball:
what is kept is what moves like one, as short paths through the frames (follow).
"""

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from nitobad.config import MODELS_DIR

WEIGHTS = MODELS_DIR / "tracknetv3-beach-volleyball" / "TrackNet_best.pt"
FUTNET_WEIGHTS = MODELS_DIR / "tracknetv3-futnet" / "TrackNet_best.pt"  # finetune.py writes them
THRESHOLD = 0.25  # of the heatmap: below the shuttle's 0.5, these weights being for another ball and another view
PART = 0.6  # width of a zoomed part, as a share of the picture's

# The path, in shares of the picture's width and at 30 frames a second
SAME = 0.01  # two framings this close saw the same thing
FIRST_STEP = 0.045  # how far the ball may go from one frame to the next, before its speed is known
GATE = 0.025  # how far from where its speed takes it, afterwards
MIN_TRAVEL = 0.025  # a path that stays within this is a still thing
MAX_GAP = 6  # frames without the ball inside one path, filled in
MIN_SEEN = 5  # sightings that make a path
# A flying ball changes its speed little from one frame to the next, kicks apart: a path that jumps about is noise
MAX_JITTER = 0.005  # median change of speed
# The beach volleyball weights place the ball a little ahead of the picture: measured on a match, the sightings of a
# frame match the ball half a frame later. Weights trained on hand labels do not.
LAG = 0.5  # frames


def default_weights() -> Path:
    return FUTNET_WEIGHTS if FUTNET_WEIGHTS.exists() else WEIGHTS


def lag_of(weights: Path) -> float:
    """What follow() needs to know about the weights that saw the ball."""
    return LAG if Path(weights) == WEIGHTS else 0.0


def framings(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """The parts of the picture read, (x, y, width, height): its left and right, zoomed, leaving out the bottom,
    where the floor near the camera is."""
    w = 2 * round(PART * width / 2)
    h = min(2 * round(w * 9 / 32), height - height % 2)
    y = min(height // 12, height - h)
    return [(0, y, w, h), (width - w, y, w, h)]


def merge(seen: list[np.ndarray], width: int) -> list[list[tuple[float, float, int]]]:
    """What the framings saw, frame by frame: [(x, y, how many saw it)]. `seen`: one (frames, 3) array per framing,
    x, y in picture pixels and visibility."""
    out = []
    for rows in zip(*seen):
        groups: list[list[np.ndarray]] = []
        for x, y, visible in rows:
            if not visible:
                continue
            point = np.array([x, y], float)
            for group in groups:
                if np.linalg.norm(point - np.mean(group, axis=0)) <= SAME * width:
                    group.append(point)
                    break
            else:
                groups.append([point])
        out.append([(*np.mean(group, axis=0).tolist(), len(group)) for group in groups])
    return out


@dataclass
class _Path:
    frames: list[int]
    points: list[np.ndarray]
    weight: float

    def speed(self) -> np.ndarray:
        if len(self.frames) < 2:
            return np.zeros(2)
        return (self.points[-1] - self.points[-2]) / (self.frames[-1] - self.frames[-2])


def _paths(candidates, width: int, step: float, max_gap: int) -> list[_Path]:
    live: list[_Path] = []
    done: list[_Path] = []
    for f, found in enumerate(candidates):
        done += [p for p in live if f - p.frames[-1] > max_gap]
        live = [p for p in live if f - p.frames[-1] <= max_gap]
        taken = set()
        if live and found:
            cost = np.full((len(live), len(found)), 1e9)
            for a, path in enumerate(live):
                gap = f - path.frames[-1]
                speed = path.speed()
                expected = path.points[-1] + speed * gap
                if len(path.frames) < 2:
                    reach = FIRST_STEP * width * step * gap
                else:  # a kick turns the ball round: room grows with its speed
                    reach = GATE * width * step + np.linalg.norm(speed) * gap
                for b, (x, y, _) in enumerate(found):
                    distance = np.linalg.norm((x, y) - expected)
                    if distance <= reach:
                        cost[a, b] = distance / reach + 0.1 * gap
            for a, b in zip(*linear_sum_assignment(cost)):
                if cost[a, b] >= 1e9:
                    continue
                x, y, votes = found[b]
                live[a].frames.append(f)
                live[a].points.append(np.array([x, y], float))
                live[a].weight += votes
                taken.add(b)
        live += [
            _Path([f], [np.array([x, y], float)], votes) for b, (x, y, votes) in enumerate(found) if b not in taken
        ]
    return done + live


def _jitter(points: np.ndarray, frames: np.ndarray) -> float:
    """The median change of speed along a path, in pixels per frame per frame."""
    speed = np.diff(points, axis=0) / np.diff(frames)[:, None]
    return float(np.median(np.linalg.norm(np.diff(speed, axis=0), axis=1))) if len(speed) > 1 else 0.0


def follow(
    candidates: list[list[tuple[float, float, int]]], width: int, fps: float = 30.0, lag: float = 0.0
) -> np.ndarray:
    """(frames, 3): x, y and 1 where the ball is seen, 2 where it is filled in between two sightings, 0 elsewhere.
    One ball at a time: of the paths that move like a ball, the surest first; a later one only gets the frames still
    free. A sighting is where the ball is `lag` frames later (lag_of)."""
    step = 30.0 / fps
    max_gap = max(1, round(MAX_GAP / step))
    out = np.zeros((len(candidates), 3), np.float32)
    paths = _paths(candidates, width, step, max_gap)
    for path in sorted(paths, key=lambda p: -p.weight):
        points, seen = np.array(path.points), np.array(path.frames)
        if len(seen) < MIN_SEEN or np.ptp(points, axis=0).max() < MIN_TRAVEL * width:
            continue
        if _jitter(points, seen) > MAX_JITTER * width * step**2:
            continue
        span = np.arange(seen[0], seen[-1] + 1)
        free = span[out[span, 2] == 0]
        own = np.intersect1d(seen, free)
        if len(own) < MIN_SEEN:
            continue
        out[free, 0] = np.interp(free, seen + lag, points[:, 0])
        out[free, 1] = np.interp(free, seen + lag, points[:, 1])
        out[free, 2] = 2
        out[own, 2] = 1
    return out


def detect(video: Path, weights: Path | None = None, progress=lambda f: None) -> list[list[tuple[float, float, int]]]:
    """Ball candidates of every frame (see merge). Loads PyTorch and the network: only when a video is analysed."""
    from nitobad.shuttle import ShuttleTracker
    from nitobad.video import ffmpeg_bin, probe

    class _Ball(ShuttleTracker):
        def _inpaint(self, xy, *_args, **_kwargs):
            return xy  # InpaintNet knows a shuttle's flight, not a ball's: nothing made up

    weights = weights or default_weights()
    meta = probe(video)
    parts = framings(meta["width"], meta["height"])
    tracker = _Ball(tracknet_file=weights, threshold=THRESHOLD)
    seen = []
    with tempfile.TemporaryDirectory() as folder:
        for i, (x, y, w, h) in enumerate(parts):
            source = Path(folder) / f"part{i}.mp4"
            command = [ffmpeg_bin(), "-v", "error", "-y", "-i", str(video), "-vf", f"crop={w}:{h}:{x}:{y}"]
            command += ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14"]
            subprocess.run(command + ["-fps_mode", "passthrough", str(source)], check=True)
            found = tracker.track(source, lambda f, i=i: progress((i + f) / len(parts)))
            found[:, :2] += (x, y) * found[:, 2:]
            seen.append(found)
    return merge(seen, meta["width"])
