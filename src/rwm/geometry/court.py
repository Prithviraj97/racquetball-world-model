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
