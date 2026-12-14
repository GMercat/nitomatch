"""Teach the ball network the futnet ball: start from the beach volleyball weights, train on hand labels.

    python -m nitomatch.sports.futnet.finetune ANNOTATIONS_FOLDER [--epochs 10]

ANNOTATIONS_FOLDER is annotate.py's: one sub-folder per labelled part, each with clip.mp4 and clip_ball.csv. The
network sees what it sees when a video is analysed (ball.py): each zoomed part of the picture at 512 x 288, its
median as the background, 8 frames at a time. Only runs of 8 labelled frames are used.

The weights are written in the models folder, never in the repository, and ball.py uses them from then on. Keep parts
aside to measure them: how well they know the parts they learnt says nothing.
"""

import argparse
import csv
import subprocess
import time
from pathlib import Path

import numpy as np

from .ball import FUTNET_WEIGHTS, WEIGHTS, framings

NET_W, NET_H = 512, 288
RADIUS = 2.5  # of the ball on the target, in pixels of the network's picture (TrackNetV3's)


def read_labels(file: Path) -> dict[int, tuple[int, int, int]]:
    with Path(file).open(newline="", encoding="utf-8") as f:
        return {int(r["Frame"]): (int(r["Visibility"]), int(r["X"]), int(r["Y"])) for r in csv.DictReader(f)}


def windows(labels: dict, frames: int, length: int) -> list[int]:
    """First frames of the runs of `length` frames that were all labelled."""
    return [s for s in range(frames - length + 1) if all(f in labels for f in range(s, s + length))]


def target(label: tuple[int, int, int], part: tuple[int, int, int, int]) -> np.ndarray:
    """What the network should answer for one frame of one part: a disc on the ball, nothing if it is not there."""
    out = np.zeros((NET_H, NET_W), np.float32)
    visible, x, y = label
    x0, y0, w, h = part
    if visible and x0 <= x < x0 + w and y0 <= y < y0 + h:
        rows, cols = np.ogrid[:NET_H, :NET_W]
        out[(cols - (x - x0) * NET_W / w) ** 2 + (rows - (y - y0) * NET_H / h) ** 2 <= RADIUS**2] = 1
    return out


def _decode(video: Path, part: tuple[int, int, int, int]) -> np.ndarray:
    """(frames, 288, 512, 3) RGB: the part, scaled as ball.py and nitobad.shuttle do."""
    from nitobad.video import ffmpeg_bin

    x, y, w, h = part
    command = [ffmpeg_bin(), "-v", "error", "-i", str(video), "-vf", f"crop={w}:{h}:{x}:{y},scale={NET_W}:{NET_H}"]
    command += ["-sws_flags", "bicubic", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, NET_H, NET_W, 3)


def load(folder: Path, length: int) -> list[dict]:
    """The labelled parts under `folder`: one entry per part of the picture of each."""
    from nitobad.video import probe

    out = []
    for file in sorted(Path(folder).glob("*/clip_ball.csv")):
        clip = file.with_name("clip.mp4")
        labels = read_labels(file)
        meta = probe(clip)
        for part in framings(meta["width"], meta["height"]):
            frames = _decode(clip, part)
            step = max(1, len(frames) // 300)
            median = np.median(frames[::step], axis=0).astype(np.uint8)
            starts = windows(labels, len(frames), length)
            out.append(
                {
                    "name": file.parent.name,
                    "part": part,
                    "frames": frames,
                    "median": median,
                    "labels": labels,
                    "starts": starts,
                }
            )
    return out


def loss(predicted, wanted):
    """TrackNetV3's weighted cross entropy: the few pixels of the ball count against all the others."""
    import torch

    p = predicted.clamp(1e-7, 1 - 1e-7)
    return -((1 - p) ** 2 * wanted * torch.log(p) + p**2 * (1 - wanted) * torch.log(1 - p)).mean()


def train(data: list[dict], weights: Path, output: Path, epochs: int, batch: int, rate: float) -> None:
    import torch

    from nitobad.device import current
    from nitobad.shuttle import TrackNet

    device = current().torch
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    length = int(checkpoint["param_dict"]["seq_len"])
    network = TrackNet((length + 1) * 3, length)
    network.load_state_dict(checkpoint["model"])
    network.to(device).train()
    for module in network.modules():  # a few labelled minutes cannot tell these statistics better: kept as they are
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()
    optimiser = torch.optim.Adam(network.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    samples = [(d, s) for d, part in enumerate(data) for s in part["starts"]]
    rng = np.random.default_rng(0)
    print(f"{len(samples)} windows of {length} frames from {len(data)} parts, on {device}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        total, began = 0.0, time.time()
        order = rng.permutation(len(samples))
        for at in range(0, len(order), batch):
            inputs, targets = [], []
            for i in order[at : at + batch]:
                part, start = data[samples[i][0]], samples[i][1]
                pictures = np.concatenate([part["median"][None], part["frames"][start : start + length]])
                wanted = np.stack([target(part["labels"][f], part["part"]) for f in range(start, start + length)])
                pictures = pictures.astype(np.float32) / 255.0
                if rng.random() < 0.5:  # a mirrored hall is as good a hall
                    pictures, wanted = pictures[:, :, ::-1], wanted[:, :, ::-1]
                pictures = np.clip(pictures * rng.uniform(0.8, 1.2) + rng.uniform(-0.05, 0.05), 0, 1)
                inputs.append(pictures.astype(np.float32).transpose(0, 3, 1, 2).reshape(-1, NET_H, NET_W))
                targets.append(wanted.copy())
            x = torch.from_numpy(np.stack(inputs)).to(device)
            y = torch.from_numpy(np.stack(targets)).to(device)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                predicted = network(x)
            value = loss(predicted.float(), y)
            scaler.scale(value).backward()
            scaler.step(optimiser)
            scaler.update()
            total += float(value.detach()) * len(x)
        schedule.step()
        state = {"model": network.state_dict(), "param_dict": checkpoint["param_dict"]}
        torch.save(state, output)
        print(f"epoch {epoch + 1}/{epochs}: loss {total / len(samples):.6f}, {time.time() - began:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the ball network on hand-labelled futnet.")
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--weights", type=Path, default=WEIGHTS, help="weights to start from")
    parser.add_argument("--output", type=Path, default=FUTNET_WEIGHTS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=4, help="windows at a time: lower it if the card runs out")
    parser.add_argument("--rate", type=float, default=1e-4)
    args = parser.parse_args()
    data = load(args.annotations, 8)
    if not sum(len(d["starts"]) for d in data):
        parser.error(f"no run of 8 labelled frames under {args.annotations}")
    train(data, args.weights, args.output, args.epochs, args.batch, args.rate)
    print(f"weights written to {args.output}")


if __name__ == "__main__":
    main()
