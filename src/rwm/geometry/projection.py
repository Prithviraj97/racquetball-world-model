"""
Camera model and projection geometry.

Conventions (see docs/ARCHITECTURE.md):
  * Camera frame = OpenCV / ZED "IMAGE" convention: x right, y down,
    z forward. Pixel projection: u = fx*X/Z + cx, v = fy*Y/Z + cy.
  * World frame = court frame (x right when facing the back wall from the
    front wall, y toward the back wall, z up).
  * A pose is stored camera -> world: X_w = R_wc @ X_c + t_wc, so t_wc is the
    camera center in the world and R_wc's columns are the camera axes
    expressed in world coordinates.
"""

import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]])

    def project(self, pts_c: np.ndarray) -> np.ndarray:
        """Camera-frame points (N,3) -> pixels (N,2). Points must have z > 0."""
        pts_c = np.atleast_2d(pts_c)
        z = pts_c[:, 2]
        return np.stack([self.fx * pts_c[:, 0] / z + self.cx,
                         self.fy * pts_c[:, 1] / z + self.cy], axis=1)

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """Pixels (N,2) -> unit viewing directions in the camera frame (N,3)."""
        pixels = np.atleast_2d(pixels)
        d = np.stack([(pixels[:, 0] - self.cx) / self.fx,
                      (pixels[:, 1] - self.cy) / self.fy,
                      np.ones(len(pixels))], axis=1)
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def backproject(self, pixels: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Pixels plus depth (z along the optical axis) -> camera-frame points."""
        pixels = np.atleast_2d(pixels)
        depth = np.asarray(depth, dtype=float)
        return np.stack([(pixels[:, 0] - self.cx) / self.fx * depth,
                         (pixels[:, 1] - self.cy) / self.fy * depth,
                         depth], axis=1)


@dataclass
class CameraPose:
    R_wc: np.ndarray  # (3,3) camera -> world rotation
    t_wc: np.ndarray  # (3,)  camera center in world coordinates

    def to_world(self, pts_c: np.ndarray) -> np.ndarray:
        return np.atleast_2d(pts_c) @ self.R_wc.T + self.t_wc

    def to_camera(self, pts_w: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(pts_w) - self.t_wc) @ self.R_wc

    def ray_directions_world(self, intr: CameraIntrinsics, pixels: np.ndarray) -> np.ndarray:
        return intr.rays(pixels) @ self.R_wc.T

    def save(self, path: str, intr: CameraIntrinsics = None, extra: dict = None) -> None:
        data = {"R_wc": self.R_wc.tolist(), "t_wc": self.t_wc.tolist()}
        if intr is not None:
            data["intrinsics"] = {"fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy}
        if extra:
            data.update(extra)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def load(path: str):
        with open(path) as f:
            d = json.load(f)
        pose = CameraPose(np.array(d["R_wc"]), np.array(d["t_wc"]))
        intr = CameraIntrinsics(**d["intrinsics"]) if "intrinsics" in d else None
        return pose, intr


def look_at_pose(position, target, up=(0.0, 0.0, 1.0)) -> CameraPose:
    """Pose of a camera at `position` looking at `target`, with world `up` upward in the image."""
    position = np.asarray(position, dtype=float)
    z_c = np.asarray(target, dtype=float) - position
    z_c /= np.linalg.norm(z_c)
    up = np.asarray(up, dtype=float)
    down = -(up - np.dot(up, z_c) * z_c)
    y_c = down / np.linalg.norm(down)
    x_c = np.cross(y_c, z_c)
    return CameraPose(np.stack([x_c, y_c, z_c], axis=1), position)


def project_world(pose: CameraPose, intr: CameraIntrinsics, pts_w: np.ndarray):
    """World points -> (pixels (N,2), depth (N,)). Depth <= 0 means behind the camera."""
    pts_c = pose.to_camera(pts_w)
    z = pts_c[:, 2]
    safe = np.where(z > 1e-9, z, np.nan)
    pix = intr.project(np.stack([pts_c[:, 0], pts_c[:, 1], safe], axis=1))
    return pix, z


def ray_plane_hit(pose: CameraPose, intr: CameraIntrinsics, pixel, court,
                  plane: str, radius: float = 0.0):
    """Ball-center position at a wall contact, from ONE pixel and the known plane
    (no depth needed):  X = C + lambda * d,  with the center on the inset plane.

    Returns the 3D point, or None if the ray does not reach that plane ahead of the camera.
    """
    axis, bound, _ = court.inset_planes(radius)[plane]
    d = pose.ray_directions_world(intr, np.asarray(pixel, dtype=float))[0]
    if abs(d[axis]) < 1e-12:
        return None
    lam = (bound - pose.t_wc[axis]) / d[axis]
    return None if lam <= 0 else pose.t_wc + lam * d


def court_edges(court) -> np.ndarray:
    """The 12 edges of the court box as (12, 2, 3) world-coordinate segments."""
    W, L, H = court.width, court.length, court.height
    c = {(i, j, k): np.array([i * W, j * L, k * H], dtype=float)
         for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    edges = []
    for (i, j, k), p in c.items():
        for axis in range(3):
            idx = [i, j, k]
            if idx[axis] == 0:
                idx[axis] = 1
                edges.append((p, c[tuple(idx)]))
    return np.array(edges)


def project_court_edges(court, pose: CameraPose, intr: CameraIntrinsics, near: float = 0.05):
    """Court edges as pixel segments for an image overlay. Segments are clipped
    to the camera's near plane; segments fully behind the camera are dropped."""
    out = []
    for a, b in court_edges(court):
        ca, cb = pose.to_camera(a)[0], pose.to_camera(b)[0]
        if ca[2] < near and cb[2] < near:
            continue
        if ca[2] < near:
            ca = ca + (cb - ca) * (near - ca[2]) / (cb[2] - ca[2])
        if cb[2] < near:
            cb = cb + (ca - cb) * (near - cb[2]) / (ca[2] - cb[2])
        out.append(intr.project(np.stack([ca, cb])))
    return out
