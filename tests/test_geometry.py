import numpy as np

from rwm.geometry.court import CourtGeometry


def test_plane_distances_at_origin():
    court = CourtGeometry(width=6.10, length=12.20, height=6.10)
    d = court.plane_distances(np.array([0.0, 0.0, 0.0]))
    assert d["left_wall"] == 0.0
    assert d["front_wall"] == 0.0
    assert d["floor"] == 0.0
    assert d["right_wall"] == 6.10
    assert d["back_wall"] == 12.20
    assert d["ceiling"] == 6.10


def test_plane_distances_at_center():
    court = CourtGeometry(width=6.0, length=12.0, height=6.0)
    d = court.plane_distances(np.array([3.0, 6.0, 3.0]))
    assert d["left_wall"] == d["right_wall"] == 3.0
    assert d["front_wall"] == d["back_wall"] == 6.0
    assert d["floor"] == d["ceiling"] == 3.0


def test_normals_point_inward():
    court = CourtGeometry(width=6.0, length=12.0, height=6.0)
    n = court.normals()
    assert np.allclose(n["left_wall"], [1, 0, 0])
    assert np.allclose(n["right_wall"], [-1, 0, 0])
    assert np.allclose(n["floor"], [0, 0, 1])
    assert np.allclose(n["ceiling"], [0, 0, -1])
