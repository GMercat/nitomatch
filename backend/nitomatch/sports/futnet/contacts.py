"""When the ball is hit or bounces, read from its path (ball.follow).

Between two contacts a ball flies on a curve close to a parabola in the picture. The path is cut into the fewest such
curves that explain it (a sighting far from them is left aside as a mistake); a contact is where one curve gives way
to the next. Next to a player it is a touch; away from everybody, a falling ball that rises again has bounced on
the floor, which then gives its place on the court.
"""

from dataclasses import dataclass

import numpy as np

# Pixels are shares of the picture's width, frames are those of a 30 fps video
TOLERANCE = 0.007  # how far from its curve a sighting of the ball may be
PENALTY = 4.0  # price of one more curve, in squared tolerances
MIN_POINTS = 4  # sightings that make a curve
MAX_SPAN = 90  # frames: no flight lasts longer without a contact
MAX_HOLE = 20  # frames without the ball: beyond, two paths that are not compared
MIN_TURN = 0.003  # change of speed (per frame) that a contact makes
REACH = 0.3  # a touch is this close to a player, in that player's height
OUT_M = 5.0  # a bounce farther than this from the court is no bounce: the ball was in the air there
MIN_BETWEEN = 7  # frames: two contacts closer than this are one, seen twice


@dataclass
class Contact:
    frame: int
    x: float
    y: float
    kind: str  # "touch", "bounce" or "turn" (the path changed with nobody there and no rise: net, or unknown)
    player: int | None = None  # index in that frame's players, for a touch
    court: tuple[float, float] | None = None  # metres, for a bounce


@dataclass
class _Curve:
    start: int  # first and last sighting it explains
    end: int
    x: np.ndarray  # polynomial coefficients over time
    y: np.ndarray

    def at(self, t: float) -> np.ndarray:
        return np.array([np.polyval(self.x, t), np.polyval(self.y, t)])

    def speed(self, t: float) -> np.ndarray:
        return np.array([np.polyval(np.polyder(self.x), t), np.polyval(np.polyder(self.y), t)])


def _fit(t: np.ndarray, p: np.ndarray, tolerance: float) -> tuple[float, np.ndarray, np.ndarray]:
    """One curve through sightings: (cost, x coefficients, y coefficients). A sighting far off costs no more than
    the tolerance, and is left out of a second fit."""
    keep = np.ones(len(t), bool)
    for _ in range(2):
        design = np.vander(t[keep], 3)
        coefficients = np.linalg.lstsq(design, p[keep], rcond=None)[0]
        error = ((np.vander(t, 3) @ coefficients - p) ** 2).sum(axis=1)
        near = error <= (2 * tolerance) ** 2
        if near.sum() < MIN_POINTS or (near == keep).all():
            break
        keep = near
    cost = float(np.minimum(error / tolerance**2, 4.0).sum())
    return cost, coefficients[:, 0], coefficients[:, 1]


def _curves(t: np.ndarray, p: np.ndarray, tolerance: float, step: float) -> list[_Curve]:
    """The cheapest cut of one stretch of sightings into curves."""
    n = len(t)
    best = np.full(n + 1, np.inf)
    best[0] = 0.0
    back: list = [None] * (n + 1)
    for j in range(MIN_POINTS, n + 1):
        for i in range(j - MIN_POINTS, -1, -1):
            if (t[j - 1] - t[i]) * step > MAX_SPAN:
                break
            if not np.isfinite(best[i]):
                continue
            cost, x, y = _fit(t[i:j] - t[i], p[i:j], tolerance)
            total = best[i] + cost + PENALTY
            if total < best[j]:
                best[j], back[j] = total, (i, x, y)
    out = []
    j = n
    while j > 0 and back[j] is not None:
        i, x, y = back[j]
        # coefficients were fitted from the curve's own start
        out.append(_Curve(int(t[i]), int(t[j - 1]), _shift(x, t[i]), _shift(y, t[i])))
        j = i
    return out[::-1]


def _shift(c: np.ndarray, origin: float) -> np.ndarray:
    """Coefficients in (t - origin) -> coefficients in t."""
    a, b, k = c
    return np.array([a, b - 2 * a * origin, a * origin**2 - b * origin + k])


def _nearest_player(point: np.ndarray, players) -> tuple[float, int | None]:
    """Distance to the closest player, in that player's height, and which one."""
    best, who = np.inf, None
    for i, d in enumerate(players):
        height = float(d.bbox[3] - d.bbox[1])
        if height <= 0:
            continue
        seen = d.kpts[d.kpts[:, 2] > 0.3, :2]
        x0, y0, x1, y1 = d.bbox
        outside = np.hypot(max(x0 - point[0], 0, point[0] - x1), max(y0 - point[1], 0, point[1] - y1))
        distance = np.linalg.norm(seen - point, axis=1).min() if len(seen) else outside
        distance = min(distance, outside + 0.5 * REACH * height) / height
        if distance < best:
            best, who = float(distance), i
    return best, who


def _lowest_foot(player) -> float:
    ankles = player.kpts[15:17]
    ankles = ankles[ankles[:, 2] > 0.3]
    return float(ankles[:, 1].max()) if len(ankles) else float(player.bbox[3])


def find_contacts(
    path: np.ndarray, width: int, players=None, floor=None, court=None, fps: float = 30.0
) -> list[Contact]:
    """Contacts along `path` (ball.follow's array). `players`: one list of detections per frame (players.py), to tell
    a touch from a bounce; `floor` maps a bounce to the court (Floor or CameraModel), and with `court` (court.Court)
    a "bounce" that falls far from it is only a turn."""
    step = 30.0 / fps
    tolerance = TOLERANCE * width
    seen = np.flatnonzero(path[:, 2] == 1)
    if len(seen) < 2 * MIN_POINTS:
        return []
    out = []
    for stretch in np.split(seen, np.flatnonzero(np.diff(seen) * step > MAX_HOLE) + 1):
        if len(stretch) < 2 * MIN_POINTS:
            continue
        curves = _curves(stretch.astype(float), path[stretch, :2].astype(float), tolerance, step)
        for before, after in zip(curves, curves[1:]):
            times = np.arange(before.end - 2, after.start + 2.5, 0.5)
            gaps = [np.linalg.norm(before.at(t) - after.at(t)) for t in times]
            when = float(times[int(np.argmin(gaps))])
            incoming, outgoing = before.speed(when), after.speed(when)
            if np.linalg.norm(outgoing - incoming) < MIN_TURN * width * step:
                continue
            point = (before.at(when) + after.at(when)) / 2
            frame = int(np.clip(round(when), 0, len(path) - 1))
            contact = _tell(frame, point, incoming, outgoing, players, floor)
            if court is not None and contact.kind == "bounce" and not _near(contact.court, court):
                contact = Contact(contact.frame, contact.x, contact.y, "turn")
            out.append(contact)
    return _once(out, MIN_BETWEEN / step)


def _near(place, court) -> bool:
    if place is None:
        return False
    x, y = place
    return -OUT_M <= x <= court.width + OUT_M and -OUT_M <= y <= court.length + OUT_M


def _once(contacts: list[Contact], closest: float) -> list[Contact]:
    """One contact where the path was cut twice around it: a touch says more than a bounce, a bounce than a turn."""
    worth = {"touch": 2, "bounce": 1, "turn": 0}
    out: list[Contact] = []
    for contact in contacts:
        if out and contact.frame - out[-1].frame < closest:
            if worth[contact.kind] > worth[out[-1].kind]:
                out[-1] = contact
        else:
            out.append(contact)
    return out


def _tell(frame, point, incoming, outgoing, players, floor) -> Contact:
    there = players[frame] if players is not None else []
    distance, who = _nearest_player(point, there)
    rises = incoming[1] > 0 and outgoing[1] < 0  # y grows downwards: falling, then rising
    # a ball that rises again at the level of someone's feet or below has met the floor, not the player
    at_feet = who is not None and point[1] >= _lowest_foot(there[who]) - 0.04 * (
        there[who].bbox[3] - there[who].bbox[1]
    )
    x, y = float(point[0]), float(point[1])
    if distance <= REACH and not (rises and at_feet):
        return Contact(frame, x, y, "touch", player=who)
    if rises:
        court = None
        if floor is not None:
            ground = floor.to_ground([point])[0]
            if np.isfinite(ground).all():
                court = (float(ground[0]), float(ground[1]))
        return Contact(frame, x, y, "bounce", court=court)
    return Contact(frame, x, y, "turn")
