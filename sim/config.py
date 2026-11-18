"""Load configs/court_physics.json and build the objects every script needs from it."""

import json
import math
import os

import numpy as np

from rwm.geometry.court import CourtGeometry
from rwm.geometry.projection import CameraIntrinsics, look_at_pose

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = os.path.join(ROOT, "configs", "court_physics.json")


def load(path: str = DEFAULT) -> dict:
    with open(path) as fh:
        cfg = json.load(fh)
    with open(os.path.join(ROOT, cfg["camera"]["intrinsics_file"])) as fh:
        cfg["_zed"] = json.load(fh)
    return cfg


def court(cfg) -> CourtGeometry:
    return CourtGeometry(*cfg["court_m"])


def intrinsics(cfg) -> CameraIntrinsics:
    k = cfg["_zed"]["left"]
    return CameraIntrinsics(k["fx"], k["fx"], k["cx"], k["cy"])  # rectified model: fy = fx


def image_size(cfg):
    return tuple(cfg["_zed"]["image_size"])


def baseline(cfg) -> float:
    return float(np.linalg.norm(cfg["_zed"]["stereo"]["T_mm"])) / 1000.0


def camera_pose(cfg):
    c = cfg["camera"]
    return look_at_pose(c["position_m"], c["target_m"])


def contact_solref(restitution: float, contact_time_s: float):
    """MuJoCo direct-mode solref (-k, -b) for a spring-damper contact with this restitution and duration:
    k = (pi / tau)^2, zeta = -ln e / sqrt(pi^2 + ln^2 e), b = 2 zeta sqrt(k)."""
    k = (math.pi / contact_time_s) ** 2
    le = math.log(restitution)
    zeta = -le / math.sqrt(math.pi ** 2 + le ** 2)
    return (-k, -2.0 * zeta * math.sqrt(k))


def ball_params(cfg):
    from sim.mujoco.court_env import BallParams
    b, r = cfg["ball"], cfg["racquet"]
    tau = b["contact_time_ms"] / 1000.0
    return BallParams(radius=b["radius_m"], mass=b["mass_kg"], cd=b["drag_cd"], friction=b["friction"],
                      solref_wall=contact_solref(b["restitution"], tau),
                      solref_racquet=contact_solref(r["restitution"], tau))
