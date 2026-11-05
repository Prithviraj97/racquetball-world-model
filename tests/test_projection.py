import numpy as np
import pytest

from rwm.geometry.court import CourtGeometry
from rwm.geometry.projection import (CameraIntrinsics, CameraPose, court_edges, look_at_pose,
                                     project_court_edges, project_world, ray_plane_hit)
from rwm.geometry.synthetic import DEFAULT_INTRINSICS, back_wall_pose

COURT = CourtGeometry(6.096, 12.192, 6.096)
INTR = DEFAULT_INTRINSICS


def test_pose_round_trip_and_proper_rotation():
    pose = back_wall_pose(COURT)
    assert np.linalg.det(pose.R_wc) == pytest.approx(1.0)
    pts = np.random.default_rng(1).uniform(-3, 3, (10, 3))
    assert pose.to_camera(pose.to_world(pts)) == pytest.approx(pts, abs=1e-12)


def test_back_wall_camera_sees_x0_wall_on_the_right():
    """The handedness trap documented in ARCHITECTURE.md."""
    pose = back_wall_pose(COURT)
    pix, z = project_world(pose, INTR, np.array([[0.0, 0.0, 2.0], [COURT.width, 0.0, 2.0]]))
    assert np.all(z > 0)
    assert pix[0, 0] > INTR.cx > pix[1, 0]  # x=0 corner is right of center, x=W is left


def test_optical_axis_hits_the_look_at_target():
    pose = look_at_pose([3.0, 11.0, 3.0], [3.0, 0.0, 2.0])
    pix, z = project_world(pose, INTR, np.array([[3.0, 0.0, 2.0]]))
    assert pix[0] == pytest.approx([INTR.cx, INTR.cy], abs=1e-9)


def test_pixel_ray_recovers_point_on_known_plane_without_depth():
    """Geometry as a measurement: a ball center touching the front wall is located from ONE pixel."""
    pose, r = back_wall_pose(COURT), 0.0286
    true_center = np.array([2.2, r, 1.7])  # center on the front-wall inset plane
    pix, _ = project_world(pose, INTR, true_center[None, :])
    hit = ray_plane_hit(pose, INTR, pix[0], COURT, "front_wall", radius=r)
    assert hit == pytest.approx(true_center, abs=1e-9)


def test_ray_that_points_away_from_plane_returns_none():
    pose = back_wall_pose(COURT)
    assert ray_plane_hit(pose, INTR, [INTR.cx, INTR.cy], COURT, "back_wall") is None


def test_court_edges_and_projection():
    edges = court_edges(COURT)
    assert edges.shape == (12, 2, 3)
    lengths = sorted(np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1))
    assert lengths == pytest.approx([6.096] * 8 + [12.192] * 4)
    segs = project_court_edges(COURT, back_wall_pose(COURT), INTR)
    assert 0 < len(segs) <= 12 and all(np.isfinite(s).all() for s in segs)


def test_pose_save_load(tmp_path):
    pose = back_wall_pose(COURT)
    pose.save(str(tmp_path / "p.json"), INTR)
    pose2, intr2 = CameraPose.load(str(tmp_path / "p.json"))
    assert pose2.R_wc == pytest.approx(pose.R_wc) and pose2.t_wc == pytest.approx(pose.t_wc)
    assert intr2 == INTR
