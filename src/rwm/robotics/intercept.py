"""Interception planning for a racquet, using the world model's prediction of the ball.

Pipeline: predicted ball path (closed-form solver from the estimated state) -> pick a contact point
in the robot's hitting zone -> choose the outgoing ball velocity that reaches a target on the front
wall -> racquet face normal and normal speed from the moving-plane impact law
    (v_out - v_r) . n = -e_r (v_in - v_r) . n,   tangential velocity unchanged (frictionless),
-> a time-parameterized racquet path (cubic Hermite) checked against speed/acceleration limits.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from rwm.dynamics.collision import simulate
from rwm.dynamics.state import BallState

G = 9.81


@dataclass
class HitPlan:
    t_hit: float              # absolute time of contact
    ball_pos: np.ndarray      # ball center at contact
    v_in: np.ndarray
    v_out: np.ndarray         # desired outgoing ball velocity
    normal: np.ndarray        # racquet face normal (points from racquet into the ball)
    speed: float              # racquet speed along the normal at contact
    racquet_pos: np.ndarray   # racquet center at contact


@dataclass
class Zone:
    y_min: float = 7.0        # hitting zone (m from the front wall)
    y_max: float = 10.5
    z_min: float = 0.3
    z_max: float = 1.8
    z_pref: float = 0.9


def aim_velocity(p, target, speed):
    """Velocity from p that reaches `target` under gravity (no drag) in time |target - p| / speed."""
    d = np.asarray(target, float) - p
    t = np.linalg.norm(d) / speed
    return d / t + np.array([0.0, 0.0, 0.5 * G * t])


def racquet_for(v_in, v_out, e_r):
    """Face normal n and racquet normal speed u that turn v_in into v_out."""
    dv = v_out - v_in
    n = dv / np.linalg.norm(dv)
    u = (v_out @ n + e_r * (v_in @ n)) / (1.0 + e_r)
    return n, u


def predict_path(state, court, radius, restitution, horizon=2.5, dt=1e-3):
    p, v = state
    hi = np.array([court.width, court.length, court.height]) - radius - 1e-6
    p = np.clip(np.asarray(p, float), radius + 1e-6, hi)  # a measured state may sit slightly in a wall
    tr = simulate(BallState(p, np.asarray(v, float), radius), court, horizon,
                  restitution=restitution)
    ts = np.arange(0.0, tr.t_end, dt)
    P = np.array([tr.state_at(t)[0] for t in ts])
    V = np.array([tr.state_at(t)[1] for t in ts])
    return ts, P, V, tr


def plan_hit(t_now, state, court, radius=0.0286, restitution=0.83, target=(3.05, 0.0, 0.6),
             out_speed=22.0, e_r=0.8, zone: Zone = Zone(), face_offset=0.004) -> Optional[HitPlan]:
    """First reachable contact point: ball moving away from the front wall (vy > 0), inside the zone,
    before its second floor bounce; prefers heights near zone.z_pref."""
    ts, P, V, tr = predict_path(state, court, radius, restitution)
    floor_t = [ev.time for ev in tr.events if ev.plane == "floor"]
    t_limit = floor_t[1] if len(floor_t) > 1 else ts[-1]
    ok = ((V[:, 1] > 0) & (P[:, 1] >= zone.y_min) & (P[:, 1] <= zone.y_max) &
          (P[:, 2] >= zone.z_min) & (P[:, 2] <= zone.z_max) & (ts < t_limit))
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return None
    run = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)[0]  # earliest stretch of valid points
    k = run[np.argmin(np.abs(P[run, 2] - zone.z_pref))]
    v_out = aim_velocity(P[k], target, out_speed)
    n, u = racquet_for(V[k], v_out, e_r)
    return HitPlan(t_now + ts[k], P[k], V[k], v_out, n, u, P[k] - n * (radius + face_offset))


def hermite(p0, v0, p1, v1, T, t):
    """Cubic Hermite position and velocity at time t in [0, T]."""
    s = np.clip(t / T, 0.0, 1.0)
    h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    d00, d10, d01, d11 = 6 * s ** 2 - 6 * s, 3 * s ** 2 - 4 * s + 1, -6 * s ** 2 + 6 * s, 3 * s ** 2 - 2 * s
    pos = h00 * p0 + h10 * T * v0 + h01 * p1 + h11 * T * v1
    vel = (d00 * p0 + d10 * T * v0 + d01 * p1 + d11 * T * v1) / T
    return pos, vel


def hermite_limits(p0, v0, p1, v1, T, n=50):
    """Peak speed and acceleration of the Hermite segment (sampled)."""
    ts = np.linspace(0, T, n)
    vel = np.array([hermite(p0, v0, p1, v1, T, t)[1] for t in ts])
    acc = np.diff(vel, axis=0) / (ts[1] - ts[0])
    return np.linalg.norm(vel, axis=1).max(), np.linalg.norm(acc, axis=1).max()


def racquet_quat(n, up=(0.0, 0.0, 1.0)):
    """Quaternion (w, x, y, z) of a racquet whose face normal (local z) is n and whose tip (local y) points
    as close to world `up` as possible, i.e. the handle hangs below the head."""
    z = np.asarray(n, float) / np.linalg.norm(n)
    up = np.asarray(up, float)
    y = up - (up @ z) * z
    if np.linalg.norm(y) < 1e-6:
        y = np.array([0.0, 1.0, 0.0]) - z[1] * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    R = np.stack([x, y, z], axis=1)
    w = np.sqrt(max(1.0 + np.trace(R), 1e-12)) / 2
    if w > 1e-3:
        q = np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    else:  # 180-degree rotation: take the largest diagonal axis
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        v = np.zeros(3)
        v[i] = np.sqrt(max(1 + R[i, i] - R[j, j] - R[k, k], 1e-12)) / 2
        v[j] = (R[j, i] + R[i, j]) / (4 * v[i])
        v[k] = (R[k, i] + R[i, k]) / (4 * v[i])
        q = np.array([(R[k, j] - R[j, k]) / (4 * v[i]), *v])
    return q / np.linalg.norm(q)


def quat_z_to(n):
    """Quaternion (w, x, y, z) rotating the local z axis onto unit vector n."""
    z = np.array([0.0, 0.0, 1.0])
    c = float(z @ n)
    if c < -1 + 1e-9:
        return np.array([0.0, 1.0, 0.0, 0.0])
    axis = np.cross(z, n)
    q = np.array([1.0 + c, *axis])
    return q / np.linalg.norm(q)
