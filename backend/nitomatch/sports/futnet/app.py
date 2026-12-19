"""The futnet application: its matches, the court marked on their video, their analysis, their results.

    <root>/videos/                 videos sent from the browser
    <root>/matches/<id>/setup.json        name, date, format, video, the court's marks
    <root>/matches/<id>/calibration.json  the marks as analyse.py reads them
    <root>/matches/<id>/results.json      what the analysis found (analyse.py), with detections.pkl and analyse.log

The videos of other folders are used where they are. The analysis takes long: it runs as a command of its own,
one at a time on the computer whatever the sport (`busy`), and can be stopped.
"""

from __future__ import annotations

import contextvars
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import unicodedata
from collections import deque
from datetime import date
from pathlib import Path

import numpy as np

from .analyse import PLAYERS_PER_SIDE, court_lines, load_marks
from .court import COURTS
from .floor import fit_floor

API = "/api/futnet"
BACKEND = Path(__file__).resolve().parents[3]
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
UPLOAD_MARGIN = 1_000_000_000  # bytes kept free on the disk for the analysis
PROGRESS = re.compile(r"^progress ([0-9.]+)")

language: contextvars.ContextVar[str] = contextvars.ContextVar("futnet_language", default="en")


def tr(en: str, fr: str) -> str:
    return fr if language.get() == "fr" else en


class Job:
    """One analysis running: a command, its progress and the end of what it says."""

    def __init__(self, match: str, command: list[str], folder: Path):
        self.match, self.folder = match, folder
        self.state, self.progress, self.error = "running", 0.0, None
        self.started, self.finished = time.time(), None
        self.log: deque[str] = deque(maxlen=40)
        self.cancelled = False
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(BACKEND), os.environ.get("PYTHONPATH")]))}
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=os.name != "nt",
            env=env,
        )
        self.thread = threading.Thread(target=self._follow, daemon=True)
        self.thread.start()

    def _follow(self):
        with (self.folder / "analyse.log").open("w", encoding="utf-8") as out:
            for line in self.process.stdout:
                found = PROGRESS.match(line)
                if found:
                    self.progress = min(1.0, float(found.group(1)))
                    continue
                out.write(line)
                out.flush()
                self.log.append(line.rstrip())
        code = self.process.wait()
        self.finished = time.time()
        if self.cancelled:
            self.state = "cancelled"
        elif code:
            self.state = "failed"
            self.error = self.log[-1] if self.log else f"exit code {code}"
        else:
            self.progress, self.state = 1.0, "done"

    def cancel(self):
        self.cancelled = True
        if self.process.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.process.pid)], capture_output=True)
        else:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)  # its ffmpeg too
            except ProcessLookupError:
                pass

    def to_json(self) -> dict:
        return {
            "match": self.match,
            "state": self.state,
            "progress": round(self.progress, 3),
            "error": self.error,
            "duration_s": round((self.finished or time.time()) - self.started),
            "log": list(self.log),
        }


class App:
    def __init__(self, root: Path, video_folders=()):
        self.root = Path(root).resolve()
        self.video_folders = [Path(f).resolve() for f in video_folders if Path(f).is_dir()]
        self.busy = None  # set by the server: says whether another sport is analysing
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._summaries: dict[str, tuple[float, dict]] = {}

    # ---- videos ---------------------------------------------------------------------------------------------
    @property
    def uploads(self) -> Path:
        return self.root / "videos"

    def videos(self) -> list[dict]:
        out = []
        for folder in [self.uploads, *self.video_folders]:
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
                    out.append(
                        {"path": path.as_posix(), "name": path.name, "size_mb": round(path.stat().st_size / 1e6, 1)}
                    )
        return out

    def safe_video(self, path: str) -> Path:
        """Only a video of the application's folders: the interface must not read any file of the computer."""
        full = Path(path).resolve() if path else None
        allowed = [self.uploads, *self.video_folders]
        if (
            full is None
            or full.suffix.lower() not in VIDEO_SUFFIXES
            or not full.is_file()
            or not any(folder in full.parents for folder in allowed)
        ):
            raise ValueError(tr(f"not a video of this computer: {path}", f"pas une vidéo de cet ordinateur : {path}"))
        return full

    def upload_target(self, name: str, size: int) -> tuple[Path, Path]:
        """Where a video sent from the browser goes, and its name while it is being written."""
        name = re.sub(r"[^\w.\- ]+", "_", Path(name or "video.mp4").name)
        if Path(name).suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError(tr("send a video (mp4, mov, mkv, avi)", "envoie une vidéo (mp4, mov, mkv, avi)"))
        self.uploads.mkdir(parents=True, exist_ok=True)
        if size + UPLOAD_MARGIN > shutil.disk_usage(self.uploads).free:
            raise ValueError(tr("not enough room on the disk", "pas assez de place sur le disque"))
        target = self.uploads / name
        if target.exists():
            raise ValueError(tr(f"{name} is already here: choose it in the list", f"{name} est déjà là : choisis-la"))
        return target, target.with_name(name + ".part")

    # ---- matches --------------------------------------------------------------------------------------------
    def folder(self, match: str) -> Path:
        folder = self.root / "matches" / match
        if not re.fullmatch(r"[a-z0-9-]+", match) or not (folder / "setup.json").is_file():
            raise LookupError(tr("no such match", "match introuvable"))
        return folder

    def setup(self, match: str) -> dict:
        return json.loads((self.folder(match) / "setup.json").read_text(encoding="utf-8"))

    def _write(self, folder: Path, name: str, data: dict):
        part = folder / (name + ".part")
        part.write_text(json.dumps(data), encoding="utf-8")
        part.replace(folder / name)

    def create(self, data: dict) -> str:
        video = self.safe_video(str(data.get("video") or ""))
        fmt = data.get("format") or "doubles"
        if fmt not in PLAYERS_PER_SIDE:
            raise ValueError(tr(f"unknown format: {fmt}", f"format inconnu : {fmt}"))
        name = str(data.get("name") or "").strip() or video.stem
        plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
        slug = re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")[:60] or "match"
        with self._lock:
            match, n = slug, 2
            while (self.root / "matches" / match).exists():
                match, n = f"{slug}-{n}", n + 1
            folder = self.root / "matches" / match
            folder.mkdir(parents=True)
        setup = {
            "name": name,
            "date": data.get("date") or date.today().isoformat(),
            "format": fmt,
            "video": video.as_posix(),
            "marks": {},
        }
        self._write(folder, "setup.json", setup)
        return match

    def matches(self) -> list[dict]:
        found = sorted((self.root / "matches").glob("*/setup.json"), key=lambda p: -p.parent.stat().st_mtime)
        return [self.info(p.parent.name) for p in found]

    def status(self, match: str) -> str:
        if (self.folder(match) / "results.json").is_file():
            return "analysed"
        return "ready" if self.setup(match)["marks"] else "new"

    def info(self, match: str) -> dict:
        setup = self.setup(match)
        folder = self.folder(match)
        court = COURTS[setup["format"]]
        job = self.jobs.get(match)
        analysed = folder / "results.json"
        video = Path(setup["video"])
        used = folder / "analysed_marks.json"
        return {
            "id": match,
            "name": setup["name"],
            "date": setup["date"],
            "format": setup["format"],
            "status": self.status(match),
            "video": {"name": video.name, "missing": not video.is_file()},
            "marks": setup["marks"],
            "court": {
                "width": court.width,
                "length": court.length,
                "net_y": court.net_y,
                "lines": [[list(a), list(b)] for a, b in court_lines(court)],
                "marks": {name: [x, y] for name, (x, y, z) in court.marks().items() if z == 0},
            },
            "stale": analysed.is_file()
            and used.is_file()
            and json.loads(used.read_text(encoding="utf-8")) != setup["marks"],
            "summary": self._summary(match, analysed) if analysed.is_file() else None,
            "job": job.to_json() if job else None,
        }

    def _summary(self, match: str, file: Path) -> dict:
        stamp = file.stat().st_mtime
        cached = self._summaries.get(match)
        if not cached or cached[0] != stamp:
            found = json.loads(file.read_text(encoding="utf-8"))
            frames = max(1, found["frames"])
            kinds = [c["kind"] for c in found["contacts"]]
            summary = {
                "duration_s": round(found["frames"] / found["fps"], 1),
                "players_seen": [sum(c is not None for c in p["court"]) / frames for p in found["players"]],
                "ball_seen": sum(v == 1 for *_, v in found["ball"]) / frames,
                "contacts": {kind: kinds.count(kind) for kind in ("touch", "bounce", "turn")},
            }
            cached = self._summaries[match] = (stamp, summary)
        return cached[1]

    def remove(self, match: str):
        folder = self.folder(match)
        if self._running(match):
            raise RuntimeError(tr("stop its analysis first", "arrête d'abord son analyse"))
        shutil.rmtree(folder)  # the video stays where it is
        self.jobs.pop(match, None)
        self._summaries.pop(match, None)

    # ---- the court ------------------------------------------------------------------------------------------
    def frame(self, match: str, at_s: float) -> bytes:
        import cv2

        capture = cv2.VideoCapture(str(self.safe_video(self.setup(match)["video"])))
        try:
            capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, at_s) * 1000)
            ok, picture = capture.read()
            if not ok:  # past the end of a short video: its first picture
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, picture = capture.read()
        finally:
            capture.release()
        if not ok:
            raise LookupError(tr("no picture at that time", "pas d'image à cet instant"))
        return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

    def fit(self, match: str, marks: dict, size: list) -> dict:
        """The court as the marks place it on the picture, and how far each click is from it."""
        court = COURTS[self.setup(match)["format"]]
        known = court.marks()
        if set(marks) - set(known):
            raise ValueError(tr("unknown mark", "repère inconnu"))
        if sum(known[name][2] == 0 for name in marks) < 4:
            raise ValueError(tr("click at least 4 marks of the floor", "clique au moins 4 repères au sol"))
        picture = {"picture_px": size, "marks": marks}
        try:
            floor = fit_floor(load_marks(picture, court, *size))
        except ValueError:
            raise ValueError(
                tr(
                    "these marks cannot place the court: spread them out (not all in a line)",
                    "ces repères ne permettent pas de placer le terrain : écarte-les (pas tous alignés)",
                )
            ) from None
        errors = {
            name: float(np.linalg.norm(floor.to_image([known[name][:2]])[0] - pixel))
            for name, pixel in marks.items()
            if known[name][2] == 0
        }
        lines = [floor.to_image(line) for line in court_lines(court)]
        return {
            "lines": [np.round(ends, 1).tolist() for ends in lines if np.isfinite(ends).all()],
            "errors": {name: round(e, 1) if np.isfinite(e) else None for name, e in errors.items()},
        }

    def save_marks(self, match: str, marks: dict, size: list) -> dict:
        if self._running(match):
            raise RuntimeError(tr("stop its analysis first", "arrête d'abord son analyse"))
        fitted = self.fit(match, marks, size)
        folder = self.folder(match)
        self._write(folder, "calibration.json", {"picture_px": size, "marks": marks})
        self._write(folder, "setup.json", {**self.setup(match), "marks": marks})
        return fitted

    # ---- the analysis ---------------------------------------------------------------------------------------
    def computing(self) -> bool:
        return any(job.state == "running" for job in self.jobs.values())

    def _running(self, match: str) -> bool:
        job = self.jobs.get(match)
        return bool(job and job.state == "running")

    def command(self, match: str) -> list[str]:
        setup, folder = self.setup(match), self.folder(match)
        video = self.safe_video(setup["video"])
        command = [sys.executable, "-u", "-m", "nitomatch.sports.futnet.analyse", str(video)]
        command += ["--calibration", str(folder / "calibration.json"), "--out", str(folder)]
        return command + ["--format", setup["format"]]

    def analyse(self, match: str) -> dict:
        folder = self.folder(match)
        marks = self.setup(match)["marks"]
        if not marks:
            raise ValueError(tr("mark the court first", "marque d'abord le terrain"))
        with self._lock:
            if self.computing() or (self.busy and self.busy()):
                raise RuntimeError(
                    tr(
                        "an analysis is already running: wait for it to end, or stop it",
                        "une analyse tourne déjà : attends qu'elle finisse ou arrête-la",
                    )
                )
            command = self.command(match)
            self._write(folder, "analysed_marks.json", marks)
            job = self.jobs[match] = Job(match, command, folder)
        return job.to_json()

    def cancel(self, match: str) -> dict:
        self.folder(match)
        job = self.jobs.get(match)
        if not job:
            raise LookupError(tr("no analysis to stop", "aucune analyse à arrêter"))
        job.cancel()
        return job.to_json()

    def results_file(self, match: str) -> Path:
        file = self.folder(match) / "results.json"
        if not file.is_file():
            raise LookupError(tr("not analysed yet", "pas encore analysé"))
        return file
