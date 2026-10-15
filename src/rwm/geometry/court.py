"""
Court world model: an axis-aligned box representation of the racquetball
court -- six orthogonal planes, chosen so each face collapses to a single
scalar bound. See docs/ARCHITECTURE.md for the coordinate convention.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class CourtGeometry:
    width: float   # x extent (left / right walls)
    length: float  # y extent (front / back walls)
    height: float  # z extent (floor / ceiling)

    def plane_distances(self, position: np.ndarray) -> dict:
        """Signed distance from `position` to each of the six bounding
        planes. Positive means inside the court."""
        x, y, z = position
        return {
            "left_wall":  x,
            "right_wall": self.width - x,
            "front_wall": y,
            "back_wall":  self.length - y,
            "floor":      z,
            "ceiling":    self.height - z,
        }

    def normals(self) -> dict:
        """Inward-pointing unit normal for each plane -- used to reflect the
        outward velocity component during a collision response."""
        return {
            "left_wall":  np.array([1.0, 0.0, 0.0]),
            "right_wall": np.array([-1.0, 0.0, 0.0]),
            "front_wall": np.array([0.0, 1.0, 0.0]),
            "back_wall":  np.array([0.0, -1.0, 0.0]),
            "floor":      np.array([0.0, 0.0, 1.0]),
            "ceiling":    np.array([0.0, 0.0, -1.0]),
        }

    def inset_planes(self, radius: float) -> dict:
        """Ball-center domain: the court shrunk by the ball radius.

        For each plane returns (axis, bound, direction): `bound` is the
        center coordinate at the moment of contact, and `direction` is -1
        if the ball approaches it by decreasing that coordinate (a lower
        face) or +1 if by increasing it (an upper face).
        """
        return {
            "left_wall":  (0, radius, -1),
            "right_wall": (0, self.width - radius, +1),
            "front_wall": (1, radius, -1),
            "back_wall":  (1, self.length - radius, +1),
            "floor":      (2, radius, -1),
            "ceiling":    (2, self.height - radius, +1),
        }

    def contains_center(self, position: np.ndarray, radius: float,
                        tol: float = 1e-9) -> bool:
        """True if a ball of `radius` centered at `position` lies inside the court."""
        x, y, z = position
        return bool(
            radius - tol <= x <= self.width - radius + tol
            and radius - tol <= y <= self.length - radius + tol
            and radius - tol <= z <= self.height - radius + tol
        )
