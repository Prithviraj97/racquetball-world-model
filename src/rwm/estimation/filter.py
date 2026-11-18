"""
Extended Kalman filter for the ball, built on the court world model.

State x = [p (3), v (3)] in the court frame. Prediction uses the closed-form event-driven solver,
so wall/floor/corner impacts are part of the process model; the state Jacobian is taken by central
finite differences of that flow map, which reproduces the saltation (jump) term at an impact as
long as the perturbed runs hit the same contacts. Measurements are the ball's pixel (u, v) and,
optionally, its stereo depth Z (camera-frame z of the center) with the range-squared noise law.
Unmodeled forces (drag, spin) enter as white acceleration noise.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from rwm.dynamics.collision import simulate
from rwm.dynamics.state import BallState
from rwm.geometry.projection import CameraIntrinsics, CameraPose

CHI2_2_95 = 5.991     # 95 % quantile of chi-square with 2 dof
CHI2_3_999 = 16.266   # 99.9 % quantile with 3 dof: outlier gate for (u, v, Z)


@dataclass
class FilterConfig:
    radius: float = 0.0286
    restitution: float = 0.83
    gravity: float = 9.81
    sigma_accel: float = 2.0     # m/s^2, unmodeled acceleration (drag is about 7 m/s^2 at 20 m/s)
    sigma_px: float = 0.5        # pixel measurement noise
    sigma_disp: float = 0.25     # disparity noise (px) for sigma_Z = Z^2 sigma_disp / (f B)
    baseline: float = 0.12
    use_depth: bool = True


class BallEKF:
    def __init__(self, court, pose: CameraPose, intr: CameraIntrinsics, cfg: FilterConfig = FilterConfig()):
        self.court, self.pose, self.intr, self.cfg = court, pose, intr, cfg
        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ models
    def _clip(self, p):
        r = self.cfg.radius + 1e-6
        hi = np.array([self.court.width, self.court.length, self.court.height]) - r
        return np.clip(p, r, hi)

    def flow(self, x: np.ndarray, dt: float) -> np.ndarray:
        """State after dt under gravity and the court's impacts (exact, closed form)."""
        if dt <= 0:
            return x.copy()
        tr = simulate(BallState(self._clip(x[:3]), x[3:].copy(), self.cfg.radius), self.court, dt,
                      gravity=self.cfg.gravity, restitution=self.cfg.restitution, rest_speed=0.0)
        p, v = tr.state_at(min(dt, tr.t_end))
        return np.concatenate([p, v])

    def _jac(self, fun, x, eps=1e-6):
        y0 = fun(x)
        J = np.zeros((len(y0), len(x)))
        for i in range(len(x)):
            d = np.zeros(len(x))
            d[i] = eps
            J[:, i] = (fun(x + d) - fun(x - d)) / (2 * eps)
        return y0, J

    def Q(self, dt):
        q = self.cfg.sigma_accel ** 2
        blk = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * q
        Q = np.zeros((6, 6))
        for k in range(3):
            Q[np.ix_([k, k + 3], [k, k + 3])] = blk
        return Q

    def h(self, x):
        pc = self.pose.to_camera(x[None, :3])[0]
        uv = self.intr.project(pc[None])[0]
        return np.array([uv[0], uv[1], pc[2]]) if self.cfg.use_depth else uv

    def R(self, z_cam):
        c = self.cfg
        diag = [c.sigma_px ** 2, c.sigma_px ** 2]
        if c.use_depth:
            diag.append((z_cam ** 2 * c.sigma_disp / (self.intr.fx * c.baseline)) ** 2)
        return np.diag(diag)

    def measurement(self, uv, z_center):
        return np.array([uv[0], uv[1], z_center]) if self.cfg.use_depth else np.asarray(uv, float)

    # ------------------------------------------------------------------ filter
    def init(self, uv0, z0, uv1, z1, dt):
        """Two-frame start: back-projected points, finite-difference velocity, broad covariance."""
        p0 = self.pose.to_world(self.intr.backproject(np.array([uv0]), np.array([z0])))[0]
        p1 = self.pose.to_world(self.intr.backproject(np.array([uv1]), np.array([z1])))[0]
        v = (p1 - p0) / dt
        v[2] -= 0.5 * self.cfg.gravity * dt  # velocity at the second frame under gravity
        self.x = np.concatenate([p1, v])
        sz = z1 ** 2 * self.cfg.sigma_disp / (self.intr.fx * self.cfg.baseline)
        sp = max(sz, 0.05)
        self.P = np.diag([sp ** 2] * 3 + [(2 * sp / dt) ** 2] * 3)

    def predict(self, dt):
        self.x, F = self._jac(lambda s: self.flow(s, dt), self.x)
        self.P = F @ self.P @ F.T + self.Q(dt)
        self.P = 0.5 * (self.P + self.P.T)

    def update(self, z, gate: Optional[float] = None):
        """Measurement update; returns the normalized innovation squared (NIS). If `gate` is given and
        the NIS exceeds it, the measurement is rejected as an outlier and the state is left unchanged."""
        zhat, H = self._jac(self.h, self.x)
        R = self.R(zhat[2] if self.cfg.use_depth else self.pose.to_camera(self.x[None, :3])[0, 2])
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T
        innov = z - zhat
        nis = float(innov @ np.linalg.solve(S, innov))
        if gate is not None and nis > gate:
            return nis
        self.x = self.x + K @ innov
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form
        return nis

    # ------------------------------------------------------------------ prediction
    def first_impact(self, x=None) -> Tuple[float, str, np.ndarray]:
        x = self.x if x is None else x
        tr = simulate(BallState(self._clip(x[:3]), x[3:].copy(), self.cfg.radius), self.court, 5.0,
                      gravity=self.cfg.gravity, restitution=self.cfg.restitution)
        ev = tr.events[0]
        return ev.time, ev.plane, ev.position

    def impact_with_covariance(self):
        """First contact (time, plane, position) and the 3x3 covariance of its position."""
        t, plane, pos = self.first_impact()

        def g(s):  # impact point, kept on the same plane so the Jacobian is well defined
            _, pl, p = self.first_impact(s)
            return p if pl == plane else np.full(3, np.nan)
        _, G = self._jac(g, self.x, eps=1e-5)
        G = np.nan_to_num(G)
        return t, plane, pos, G @ self.P @ G.T


def in_plane_mahalanobis2(err: np.ndarray, cov: np.ndarray, plane_axis: int) -> float:
    """Squared Mahalanobis distance of an impact-point error, using the two in-plane axes."""
    keep = [i for i in range(3) if i != plane_axis]
    e, C = err[keep], cov[np.ix_(keep, keep)]
    return float(e @ np.linalg.solve(C, e))
