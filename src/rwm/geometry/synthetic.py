"""
Synthetic calibration data: simulate what the real court visit will give us,
from a known camera pose, so the whole pipeline can be tested (and dry-run)
before anyone is at the court.

Noise models: landmark pixels get Gaussian noise (clicking error); stereo depth
gets the standard range-squared model  sigma_Z = Z^2 * sigma_d / (f * B).
Default intrinsics are illustrative 1080p values, not a ZED calibration.
"""

import csv
from typing import Dict

import numpy as np

from rwm.geometry.calibration import Observation
from rwm.geometry.projection import (CameraIntrinsics, CameraPose, look_at_pose,
                                     project_world)

IMAGE_SIZE = (1920, 1080)
DEFAULT_INTRINSICS = CameraIntrinsics(fx=700.0, fy=700.0, cx=960.0, cy=540.0)
LANDMARK_HEADER = ["id", "type", "description", "x_nominal_m", "y_nominal_m", "z_nominal_m",
                   "x_m", "y_m", "z_m", "method", "holdout", "visible_poseA", "visible_poseB", "notes"]


def nominal_landmarks(court) -> Dict[str, np.ndarray]:
    """The landmark set of docs/field/landmarks_template.csv, for a given court box."""
    W, L, H = court.width, court.length, court.height
    pts = {"N01": (0, 0, 0), "N02": (W, 0, 0), "N03": (0, 0, H), "N04": (W, 0, H),
           "N05": (0, L, 0), "N06": (W, L, 0),
           "N07": (0, 6.096, 0), "N08": (W, 6.096, 0), "N09": (0, 4.572, 0),
           "N10": (W, 4.572, 0), "N11": (0, 7.620, 0), "N12": (W, 7.620, 0),
           "T01": (1.524, 0, 1.524), "T02": (4.572, 0, 1.524), "T03": (1.524, 0, 3.048),
           "T04": (4.572, 0, 3.048), "T05": (1.524, 0, 4.572), "T06": (4.572, 0, 4.572),
           "T07": (1.524, 3.048, 0), "T08": (4.572, 3.048, 0), "T09": (1.524, 9.144, 0),
           "T10": (4.572, 9.144, 0), "T11": (0, 3.048, 1.524), "T12": (0, 9.144, 3.048),
           "T13": (W, 3.048, 3.048), "T14": (W, 9.144, 1.524)}
    return {k: np.array(v, dtype=float) for k, v in pts.items()}


def back_wall_pose(court, height: float = 4.0) -> CameraPose:
    """A camera high on the back wall, centered, looking at the front wall."""
    return look_at_pose([court.width / 2, court.length - 0.3, height],
                        [court.width / 2, 0.0, 2.0])


def simulate_observations(pose: CameraPose, intr: CameraIntrinsics, landmarks: Dict[str, np.ndarray],
                          pixel_sigma: float = 0.5, disparity_sigma: float = 0.25,
                          baseline: float = 0.12, rng=None, min_depth: float = 0.5,
                          image_size=IMAGE_SIZE) -> Dict[str, Observation]:
    """Noisy pixel + depth-derived camera-frame observations for the landmarks the camera can see."""
    rng = rng or np.random.default_rng(0)
    out = {}
    for lid, w in landmarks.items():
        pix, z = project_world(pose, intr, w[None, :])
        if not z[0] > min_depth:
            continue
        uv = pix[0] + rng.normal(0.0, pixel_sigma, 2)
        if not (0 <= uv[0] < image_size[0] and 0 <= uv[1] < image_size[1]):
            continue
        sigma_z = z[0] ** 2 * disparity_sigma / (intr.fx * baseline)
        xyz_cam = intr.backproject(uv[None, :], np.array([z[0] + rng.normal(0.0, sigma_z)]))[0]
        out[lid] = Observation(lid, uv, xyz_cam)
    return out


def write_landmarks_csv(path: str, landmarks: Dict[str, np.ndarray], holdout=()) -> None:
    """Write a filled-in landmarks.csv (measured == given coordinates)."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(LANDMARK_HEADER)
        for lid, p in landmarks.items():
            w.writerow([lid, "synthetic", "", *[f"{x:.4f}" for x in p], *[f"{x:.4f}" for x in p],
                        "synthetic", "1" if lid in holdout else "", "", "", ""])
