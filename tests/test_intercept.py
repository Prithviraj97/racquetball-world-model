import numpy as np

from rwm.geometry.court import CourtGeometry
from rwm.robotics.intercept import (G, Zone, aim_velocity, hermite, plan_hit, quat_z_to, racquet_for,
                                    racquet_quat)

COURT = CourtGeometry(6.10, 12.19, 6.10)


def _moving_plane_impact(v_in, n, u, e):
    """Independent statement of the impact law for a plane moving with velocity u*n."""
    vr = u * n
    rel = v_in - vr
    return vr + rel - (1 + e) * (rel @ n) * n


def test_racquet_produces_the_desired_outgoing_velocity():
    v_in = np.array([1.0, 12.0, -2.0])
    v_out = np.array([-0.5, -20.0, 4.0])
    n, u = racquet_for(v_in, v_out, 0.8)
    assert np.allclose(_moving_plane_impact(v_in, n, u, 0.8), v_out, atol=1e-9)


def test_aim_velocity_reaches_target():
    p, target = np.array([2.0, 9.0, 0.8]), np.array([3.05, 0.0, 0.6])
    v = aim_velocity(p, target, 22.0)
    t = np.linalg.norm(target - p) / 22.0
    assert np.allclose(p + v * t + 0.5 * np.array([0, 0, -G]) * t ** 2, target, atol=1e-9)


def test_hermite_endpoints():
    p0, v0, p1, v1, T = np.zeros(3), np.array([1.0, 0, 0]), np.array([1.0, 2, 3]), np.array([0, 5.0, 0]), 0.4
    assert np.allclose(hermite(p0, v0, p1, v1, T, 0.0), (p0, v0))
    assert np.allclose(hermite(p0, v0, p1, v1, T, T), (p1, v1))


def test_quat_maps_z_to_normal():
    n = np.array([0.3, -0.9, 0.2])
    n /= np.linalg.norm(n)
    w, x, y, z = quat_z_to(n)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    assert np.allclose(R @ [0, 0, 1], n)


def test_plan_hit_is_in_zone_and_after_the_front_wall():
    plan = plan_hit(0.0, (np.array([3.0, 9.5, 1.0]), np.array([0.3, -18.0, 3.0])), COURT)
    zone = Zone()
    assert plan is not None and plan.v_in[1] > 0
    assert zone.y_min <= plan.ball_pos[1] <= zone.y_max and zone.z_min <= plan.ball_pos[2] <= zone.z_max
    assert plan.t_hit > 0.53  # front-wall contact of this shot is at 0.526 s
    assert np.isclose(np.linalg.norm(plan.ball_pos - plan.racquet_pos), 0.0286 + 0.004)


def _rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def test_racquet_quat_face_and_handle_down():
    for n in ([0.3, -0.9, 0.2], [0, 1.0, 0], [0, -1.0, 0], [0.1, 0.2, -0.97], [0, 0, 1.0]):
        n = np.asarray(n) / np.linalg.norm(n)
        R = _rot(racquet_quat(n))
        assert np.allclose(R @ [0, 0, 1], n, atol=1e-9)
        assert np.isclose(np.linalg.det(R), 1.0)
        if abs(n[2]) < 0.99:  # tip points as far up as the face allows
            assert (R @ [0, 1, 0])[2] > 0
