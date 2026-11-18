"""Reader for the rwm dataset layout. Simulator and real camera write the same folders;
rwm never imports the simulator.

    <folder>/meta.json                 image_size, fps, intrinsics_left/right, pose_left/right,
                                       baseline_m, court_m, source ("blender" | "zed")
    <folder>/left/NNNN.png, right/NNNN.png
    <folder>/depth/NNNN.npz            key "depth": planar camera-Z of the left camera (m), NaN = none
    <folder>/landmarks.csv             (calibration folders)
    <folder>/gt/...                    simulation only: ball.csv, events.csv, landmark_pixels.csv
"""

import csv
import json
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from rwm.geometry.court import CourtGeometry
from rwm.geometry.projection import CameraIntrinsics, CameraPose


@dataclass
class Recording:
    folder: str
    meta: dict
    intr: CameraIntrinsics
    pose_left: CameraPose
    pose_right: CameraPose
    court: CourtGeometry

    @property
    def image_size(self):
        return tuple(self.meta["image_size"])

    def path(self, *parts) -> str:
        return os.path.join(self.folder, *parts)

    def frames(self, camera: str = "left") -> List[int]:
        d = self.path(camera)
        return sorted(int(f[:-4]) for f in os.listdir(d) if f.endswith(".png")) if os.path.isdir(d) else []

    def depth(self, frame: int) -> np.ndarray:
        return np.load(self.path("depth", f"{frame:04d}.npz"))["depth"].astype(np.float64)

    def image(self, frame: int, camera: str = "left") -> np.ndarray:
        """RGB float image in [0, 1], shape (H, W, 3). Needs matplotlib (scripts only)."""
        import matplotlib.image as mpimg
        im = mpimg.imread(self.path(camera, f"{frame:04d}.png"))
        return im[..., :3].astype(np.float64)

    def read_csv(self, *parts) -> List[Dict[str, str]]:
        with open(self.path(*parts), newline="") as fh:
            return list(csv.DictReader(fh))


def _pose(d: dict) -> CameraPose:
    return CameraPose(np.array(d["R_wc"], dtype=float), np.array(d["t_wc"], dtype=float))


def load_recording(folder: str) -> Recording:
    with open(os.path.join(folder, "meta.json")) as fh:
        meta = json.load(fh)
    i = meta["intrinsics_left"]
    return Recording(folder, meta, CameraIntrinsics(i["fx"], i["fy"], i["cx"], i["cy"]),
                     _pose(meta["pose_left"]), _pose(meta["pose_right"]), CourtGeometry(*meta["court_m"]))
