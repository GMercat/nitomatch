"""Label the ball by hand on a part of a video, to train and to measure the ball tracking.

    python -m nitomatch.sports.futnet.annotate VIDEO --start 150 --seconds 20 --guess

A page on this computer only shows the part, frame after frame: one click places the ball. With --guess the tracking
(ball.py) says first where it sees it, and a key accepts that. Labels are saved at each click, in the CSV TrackNetV3
trains on (Frame, Visibility, X, Y), next to the clip they belong to:

    VIDEO's folder/annotations/<video name>_<start>s/clip.mp4, clip_ball.csv, guesses.json

These folders hold pictures of real people: they stay out of the repository. A label left unmade is not written:
only frames someone looked at are data.
"""

import argparse
import csv
import json
import subprocess
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("annotate.html")


class Labels:
    """The labelled frames of one clip, kept on disk in TrackNetV3's CSV."""

    def __init__(self, file: Path, frames: int, width: int, height: int) -> None:
        self.file, self.frames, self.width, self.height = Path(file), frames, width, height
        self.items: dict[int, tuple[int, int, int]] = {}  # frame -> (visibility, x, y)
        self.lock = threading.Lock()
        if self.file.exists():
            with self.file.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.items[int(row["Frame"])] = (int(row["Visibility"]), int(row["X"]), int(row["Y"]))

    def set(self, frame: int, visibility: int | None, x: float = 0, y: float = 0) -> None:
        """visibility 1: the ball is at (x, y); 0: it cannot be seen; None: forget the frame."""
        if not 0 <= frame < self.frames:
            raise ValueError(f"no frame {frame}")
        if visibility not in (None, 0, 1):
            raise ValueError("visibility is 0, 1 or null")
        if visibility == 1 and not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError("the ball is outside the picture")
        with self.lock:
            if visibility is None:
                self.items.pop(frame, None)
            else:
                self.items[frame] = (visibility, round(x), round(y)) if visibility else (0, 0, 0)
            self._save()

    def _save(self) -> None:
        part = self.file.with_suffix(".part")
        with part.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Frame", "Visibility", "X", "Y"])
            writer.writerows([frame, *self.items[frame]] for frame in sorted(self.items))
        part.replace(self.file)  # never a half-written file, even if stopped here


def make_server(frames: list[bytes], labels: Labels, guesses: dict, fps: float, port: int = 0) -> ThreadingHTTPServer:
    """The page's server, for this computer only. `frames`: one JPEG per frame."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _local(self) -> bool:
            # a web page elsewhere must not reach these pictures through a name that points here
            port = self.server.server_address[1]
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self) -> None:
            if not self._local():
                return self._send(b"forbidden", "text/plain", 403)
            if self.path == "/":
                return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/state":
                state = {
                    "frames": len(frames),
                    "fps": fps,
                    "width": labels.width,
                    "height": labels.height,
                    "labels": labels.items,
                    "guesses": guesses,
                }
                return self._send(json.dumps(state).encode(), "application/json")
            name = self.path.removeprefix("/frame/").removesuffix(".jpg")
            if self.path.startswith("/frame/") and name.isdigit() and int(name) < len(frames):
                return self._send(frames[int(name)], "image/jpeg")
            self._send(b"not found", "text/plain", 404)

        def do_POST(self) -> None:
            # asking for JSON makes a browser refuse to send this from another site
            if not self._local() or self.headers.get("Content-Type") != "application/json" or self.path != "/label":
                return self._send(b"forbidden", "text/plain", 403)
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                labels.set(int(data["frame"]), data["visibility"], float(data.get("x", 0)), float(data.get("y", 0)))
            except (ValueError, KeyError, TypeError) as error:
                return self._send(str(error).encode(), "text/plain", 400)
            self._send(b"{}", "application/json")

        def log_message(self, *_args) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def cut(video: Path, clip: Path, start: float, seconds: float) -> None:
    """The part to label, as its own video: its frame numbers are those of the labels."""
    from nitobad.video import ffmpeg_bin

    part = clip.with_name("part.mp4")
    command = [ffmpeg_bin(), "-v", "error", "-y", "-ss", str(start), "-i", str(video), "-t", str(seconds)]
    subprocess.run(command + ["-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(part)], check=True)
    part.replace(clip)


def guess(clip: Path, file: Path, width: int) -> dict[int, tuple[int, int]]:
    """Where the tracking sees the ball: frame -> (x, y). Kept in `file`, computed once."""
    if file.exists():
        return {int(k): tuple(v) for k, v in json.loads(file.read_text(encoding="utf-8")).items()}
    from .ball import default_weights, detect, follow, lag_of

    weights = default_weights()
    path = follow(detect(clip, weights), width, lag=lag_of(weights))
    found = {i: (round(float(x)), round(float(y))) for i, (x, y, state) in enumerate(path) if state}
    file.write_text(json.dumps(found), encoding="utf-8")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Label the ball by hand on a part of a video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--start", type=float, default=0, help="seconds into the video (default 0)")
    parser.add_argument("--seconds", type=float, default=20, help="length of the part (default 20)")
    parser.add_argument("--guess", action="store_true", help="show where the tracking sees the ball first")
    parser.add_argument("--out", type=Path, help="folder of the labels (default: annotations/ next to the video)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    import cv2

    if not args.video.is_file():
        parser.error(f"no such video: {args.video}")
    if not 0 < args.seconds <= 120:
        parser.error("--seconds: between 0 and 120, the frames are kept in memory")
    out = args.out or args.video.parent / "annotations"
    folder = out / f"{args.video.stem}_{args.start:g}s"
    folder.mkdir(parents=True, exist_ok=True)
    clip = folder / "clip.mp4"
    if not clip.exists():
        print("cutting the part to label...")
        cut(args.video, clip, args.start, args.seconds)

    capture = cv2.VideoCapture(str(clip))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frames, width, height = [], 0, 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        frames.append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    if not frames:
        parser.error("no frame to label: is --start past the end of the video?")

    guesses = {}
    if args.guess:
        print("looking for the ball first (a minute or two)...")
        guesses = guess(clip, folder / "guesses.json", width)

    labels = Labels(folder / "clip_ball.csv", len(frames), width, height)
    server = make_server(frames, labels, guesses, fps, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"{len(frames)} frames, {len(labels.items)} already labelled, saved in {labels.file}")
    print(f"open {url} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
