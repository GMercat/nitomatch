"""The players of a futnet match: detected zoomed on each half court, then followed.

In a hall, filmed from behind an end line, the far players are a few dozen pixels high: a pose model given the whole
picture misses them most of the time. So each half court is cut out and looked at on its own (zones), with a person
detector, which finds small people better than a pose model; the pose is then read on each person's own cutout.

Who is a player is decided on the floor: inside the court and its margins, and not beside the net outside the
sidelines, where the referees stand. The following of the players is the racket sports' tracker (nitobad.tracker),
given the futnet court.
"""

from dataclasses import dataclass

import numpy as np

from nitobad.config import MODELS_DIR
from nitobad.detect import Detection, appearance, foot_point
from nitobad.tracker import TrackerConfig, find_init_frame, track

from .court import Court

BACK_MARGIN_M = 3.5  # behind the end lines: a server stands there
SIDE_MARGIN_M = 1.5  # beside the sidelines, away from the net
NET_SIDE_M = 1.0  # this close to the net's line and outside the sidelines: a referee by a pole
# The following's tolerances, in metres. Filmed from head height, the far half is seen almost edge on: a few pixels
# under a far player's feet are several metres on the floor, far more than a player moves from one frame to the next
# (the racket sports' 1.4 m gate lost a far player on half of the frames).
GATE_M = 6.0
GATE_MAX_M = 12.0
PLAY_MARGIN_M = 2.5  # receivers and servers stand well behind the end lines
HEAD_M = 2.3  # room kept above the feet in a zone: a player with an arm up, or in the air
MIN_ZONE_PX = 32


def is_on_court(position, court: Court) -> bool:
    """Whether someone standing there (court metres) may be a player."""
    x, y = position
    if not (np.isfinite(x) and np.isfinite(y)):
        return False
    if not (-SIDE_MARGIN_M <= x <= court.width + SIDE_MARGIN_M):
        return False
    if not (-BACK_MARGIN_M <= y <= court.length + BACK_MARGIN_M):
        return False
    beside = x < 0 or x > court.width
    return not (beside and abs(y - court.net_y) <= NET_SIDE_M)


def zones(floor, court: Court, width: int, height: int) -> list[tuple[int, int, int, int]]:
    """The part of the picture (x0, y0, x1, y1) that holds each half court, its margins and the players' heads.
    `floor` maps court metres to pixels (Floor or CameraModel). A half out of the picture has no zone."""
    out = []
    for y0, y1 in ((-BACK_MARGIN_M, court.net_y), (court.net_y, court.length + BACK_MARGIN_M)):
        ground = np.array(
            [
                (x, y)
                for x in np.linspace(-SIDE_MARGIN_M, court.width + SIDE_MARGIN_M, 9)
                for y in np.linspace(y0, y1, 9)
            ]
        )
        feet = floor.to_image(ground)
        # pixels per metre there, across or along, whichever the view shortens less
        metre = np.maximum(
            np.linalg.norm(floor.to_image(ground + (0.5, 0)) - floor.to_image(ground - (0.5, 0)), axis=1),
            np.linalg.norm(floor.to_image(ground + (0, 0.5)) - floor.to_image(ground - (0, 0.5)), axis=1),
        )
        seen = np.isfinite(feet).all(axis=1) & np.isfinite(metre)
        seen &= (feet[:, 0] > -0.5 * width) & (feet[:, 0] < 1.5 * width) & (feet[:, 1] < 1.5 * height)
        if not seen.any():
            continue
        feet, metre = feet[seen], metre[seen]
        box = (
            max(0, int(feet[:, 0].min())),
            max(0, int((feet[:, 1] - HEAD_M * metre).min())),
            min(width, int(np.ceil(feet[:, 0].max()))),
            min(height, int(np.ceil(feet[:, 1].max()))),
        )
        if box[2] - box[0] >= MIN_ZONE_PX and box[3] - box[1] >= MIN_ZONE_PX:
            out.append(box)
    return out


def overlap(a, b) -> float:
    """Intersection over union of two boxes (x1, y1, x2, y2)."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    both = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both
    return both / union if union > 0 else 0.0


def merge_boxes(boxes, scores, threshold: float = 0.55) -> list[int]:
    """Which boxes to keep when zones overlap and see the same person twice: the surest first."""
    keep: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda k: -scores[k]):
        if all(overlap(boxes[i], boxes[k]) < threshold for k in keep):
            keep.append(i)
    return keep


@dataclass
class DetectorSettings:
    person_model: str = "yolo11m.pt"
    pose_model: str = "yolo11m-pose.pt"
    zone_size: int = 1280  # the detector's input for a zone
    pose_size: int = 384  # the pose model's input for one person
    confidence: float = 0.15  # low on purpose: the court filter and the tracker sort the doubtful ones


class PlayerDetector:
    """Loads PyTorch and the models: built only when a video is analysed."""

    def __init__(self, floor, court: Court, width: int, height: int, settings: DetectorSettings | None = None) -> None:
        from ultralytics import YOLO
        from ultralytics.utils.downloads import attempt_download_asset

        from nitobad import device
        from nitobad.detectors.yolo import device_name, precision

        self.floor, self.court = floor, court
        self.settings = settings or DetectorSettings()
        self.zones = zones(floor, court, width, height)
        chosen = device.current()
        self.options = {"device": device_name(chosen), "verbose": False, **precision(chosen.half)}
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.person = YOLO(str(attempt_download_asset(MODELS_DIR / self.settings.person_model)))
        self.pose = YOLO(str(attempt_download_asset(MODELS_DIR / self.settings.pose_model)))

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """The people of one frame who may be players, with their pose and their place on the court."""
        boxes, scores = [], []
        for x0, y0, x1, y1 in self.zones:
            found = self.person.predict(
                frame[y0:y1, x0:x1],
                imgsz=self.settings.zone_size,
                conf=self.settings.confidence,
                classes=[0],
                **self.options,
            )[0].boxes
            for box, score in zip(found.xyxy.cpu().numpy(), found.conf.cpu().numpy()):
                boxes.append(box + (x0, y0, x0, y0))
                scores.append(float(score))
        kept = []
        for i in merge_boxes(boxes, scores):
            box = boxes[i].astype(np.float64)
            # a first place from the box alone, to leave out the hall before reading any pose
            if is_on_court(self.floor.to_ground([((box[0] + box[2]) / 2, box[3])])[0], self.court):
                kept.append((box, scores[i]))
        return self._with_pose(frame, kept)

    def _with_pose(self, frame: np.ndarray, kept: list) -> list[Detection]:
        if not kept:
            return []
        height, width = frame.shape[:2]
        cuts, origins = [], []
        for box, _ in kept:
            pad = 0.15 * np.array([box[2] - box[0], box[3] - box[1]])
            x0, y0 = np.maximum(box[:2] - pad, 0).astype(int)
            x1, y1 = np.minimum(box[2:] + pad, (width, height)).astype(int)
            cuts.append(frame[y0:y1, x0:x1])
            origins.append(np.array([x0, y0]))
        results = self.pose.predict(cuts, imgsz=self.settings.pose_size, conf=0.05, classes=[0], **self.options)
        out = []
        for (box, score), origin, result in zip(kept, origins, results):
            keypoints = np.zeros((17, 3), dtype=np.float32)
            if result.boxes is not None and len(result.boxes):
                found = result.boxes.xyxy.cpu().numpy() + np.r_[origin, origin]
                best = int(np.argmax([overlap(box, other) for other in found]))
                if overlap(box, found[best]) > 0.3:  # else a neighbour's pose: better none
                    keypoints = result.keypoints.data[best].cpu().numpy().astype(np.float32).copy()
                    keypoints[:, :2] += origin
            detection = Detection(bbox=box, conf=score, kpts=keypoints)
            detection.foot_img = foot_point(box, keypoints)
            detection.court = self.floor.to_ground([detection.foot_img])[0]
            detection.app = appearance(frame, box, keypoints)
            if is_on_court(detection.court, self.court):
                out.append(detection)
        return out


def tracker_config(court: Court, players_per_side: int, fps: float) -> TrackerConfig:
    return TrackerConfig(
        players_per_side=players_per_side,
        fps=fps,
        court_width=court.width,
        court_length=court.length,
        net_y=court.net_y,
        lateral_margin=SIDE_MARGIN_M,
        back_margin=BACK_MARGIN_M,
        ignore_static_officials=True,
        one_outfit_per_side=True,
        fix_swaps=False,  # partners wear one kit: their outfits cannot tell them apart
        gate_base=GATE_M,
        gate_max=GATE_MAX_M,
        play_margin=PLAY_MARGIN_M,
    )


def follow(detections: list[list[Detection]], court: Court, players_per_side: int, fps: float) -> np.ndarray:
    """assign[player, frame] = index of the detection (-1: not seen). The first players_per_side rows are side A.
    Raises ValueError when no frame shows every player."""
    start = find_init_frame(
        detections,
        players_per_side,
        court_width=court.width,
        court_length=court.length,
        net_y=court.net_y,
        gap=max(1, int(round(fps / 2))),
    )
    if start is None:
        raise ValueError("no frame shows every player on the court: check the court's marks and the format")
    return track(detections, tracker_config(court, players_per_side, fps), start)
