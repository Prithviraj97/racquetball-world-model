import numpy as np

from rwm.dynamics.collision import simulate
from rwm.dynamics.state import BallState
from rwm.estimation.filter import BallEKF, FilterConfig
from rwm.geometry.court import CourtGeometry
from rwm.geometry.projection import CameraIntrinsics, look_at_pose

COURT = CourtGeometry(6.096, 12.192, 6.096)
POSE = look_at_pose([3.048, 11.9, 3.5], [3.048, 0.0, 1.5])
INTR = CameraIntrinsics(534.27, 534.27, 650.36, 363.85)
FPS = 60.0


def _truth(v0=(1.0, -18.0, 3.0), n=40):
    tr = simulate(BallState(np.array([3.0, 9.5, 1.0]), np.array(v0, float)), COURT, 2.0, restitution=0.83)
    t = np.arange(n) / FPS
    return t, np.array([np.concatenate(tr.state_at(tk)) for tk in t]), tr


def _run(cfg, rng, t, X, noise=True):
    ekf = BallEKF(COURT, POSE, INTR, cfg)
    meas = []
    for x in X:
        pc = POSE.to_camera(x[None, :3])[0]
        uv = INTR.project(pc[None])[0]
        z = pc[2]
        if noise:
            uv = uv + rng.normal(0, cfg.sigma_px, 2)
            z = z + rng.normal(0, z ** 2 * cfg.sigma_disp / (INTR.fx * cfg.baseline))
        meas.append((uv, z))
    ekf.init(*meas[0], *meas[1], 1 / FPS)
    nees = []
    for k in range(2, len(t)):
        ekf.predict(1 / FPS)
        ekf.update(ekf.measurement(*meas[k]))
        e = ekf.x - X[k]
        nees.append(e @ np.linalg.solve(ekf.P, e))
    return ekf, np.array(nees)


def test_flow_through_wall_matches_solver():
    t, X, tr = _truth()
    ekf = BallEKF(COURT, POSE, INTR, FilterConfig())
    k0 = 25                          # front-wall impact at ~0.53 s lies between frames 31 and 32
    x = ekf.flow(X[k0], 10 / FPS)
    assert np.allclose(x, X[k0 + 10], atol=1e-9)


def test_noise_free_measurements_track_the_truth():
    t, X, _ = _truth()
    ekf, _ = _run(FilterConfig(sigma_accel=0.01), np.random.default_rng(0), t, X, noise=False)
    assert np.linalg.norm(ekf.x[:3] - X[-1, :3]) < 0.01


def test_nees_is_consistent_before_and_after_an_impact():
    """Average NEES over runs near the state dimension 6, on frames after convergence. The two frames
    that straddle the impact are excluded: there a few-ms timing error puts the estimate on the other
    side of the bounce (velocity flipped), which a single-mode EKF cannot represent."""
    rng = np.random.default_rng(1)
    t, X, tr = _truth()
    cfg = FilterConfig(sigma_accel=0.01)
    frames = np.arange(2, len(t))
    near = np.abs(t[frames] - tr.events[0].time) < 1.5 / FPS
    keep = (frames >= 10) & ~near
    vals = np.concatenate([_run(cfg, rng, t, X)[1][keep] for _ in range(40)])
    assert 4.0 < vals.mean() < 7.5, vals.mean()


def test_impact_covariance_shrinks_with_more_frames():
    rng = np.random.default_rng(2)
    t, X, _ = _truth()
    ekf_short, _ = _run(FilterConfig(), rng, t[:8], X[:8])
    ekf_long, _ = _run(FilterConfig(), rng, t[:20], X[:20])
    c_short = ekf_short.impact_with_covariance()[3]
    c_long = ekf_long.impact_with_covariance()[3]
    assert np.trace(c_long[[0, 2]][:, [0, 2]]) < np.trace(c_short[[0, 2]][:, [0, 2]])


def test_gate_rejects_an_outlier():
    t, X, _ = _truth()
    ekf, _ = _run(FilterConfig(), np.random.default_rng(3), t[:15], X[:15], noise=False)
    x_before = ekf.x.copy()
    ekf.predict(1 / FPS)
    x_pred = ekf.x.copy()
    pc = POSE.to_camera(X[15][None, :3])[0]
    bad = ekf.measurement(INTR.project(pc[None])[0], pc[2] + 5.0)  # depth hit the wall behind the ball
    nis = ekf.update(bad, gate=16.266)
    assert nis > 16.266 and np.allclose(ekf.x, x_pred) and not np.allclose(x_before, x_pred)
