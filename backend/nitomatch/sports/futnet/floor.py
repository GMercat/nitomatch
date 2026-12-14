"""The floor alone, mapped from its marks: for a court whose marks do not fit a camera (lens.py).

A camera fit asks the clicks and the court's sizes to agree with the way a lens sees: a court set up for the day,
a little off the official sizes, can fail that. A homography of the floor takes any four marks as they are, so the
positions between them stay usable. It knows nothing above the floor (no ball height) and ignores the lens.
"""

from dataclasses import dataclass

import numpy as np

from .lens import KnownPoint, _ground_homography, check_geometry


@dataclass
class Floor:
    matrix: np.ndarray  # 3x3, court metres (x, y, 1) -> pixels, positive third term on the camera's side

    def to_image(self, points) -> np.ndarray:
        """Floor points (N, 2) in metres -> pixels (N, 2). NaN behind the camera."""
        return _apply(self.matrix, points)

    def to_ground(self, pixels) -> np.ndarray:
        """Pixels (N, 2) -> court metres (N, 2). NaN above the horizon."""
        return _apply(np.linalg.inv(self.matrix), pixels)


def _apply(matrix: np.ndarray, points) -> np.ndarray:
    p = np.asarray(points, float).reshape(-1, 2)
    out = np.c_[p, np.ones(len(p))] @ matrix.T
    with np.errstate(divide="ignore", invalid="ignore"):
        mapped = out[:, :2] / out[:, 2:3]
    mapped[~(out[:, 2] > 0)] = np.nan
    return mapped


def fit_floor(points: list[KnownPoint]) -> Floor:
    """Homography from the marks on the floor (at least 4, not in a row); marks in the air are left aside."""
    check_geometry(points)
    on_floor = [p for p in points if p.xyz[2] == 0]
    world = np.array([p.xyz[:2] for p in on_floor], float)
    matrix = _ground_homography(world, np.array([p.pixel for p in on_floor], float), [], [])
    if np.median(np.c_[world, np.ones(len(world))] @ matrix[2]) < 0:
        matrix = -matrix
    return Floor(matrix)
