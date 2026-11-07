import json

import numpy as np

from rwm.data.dataset import load_recording
from rwm.perception.blob import blue_score, find_blob, magenta_score, window_centroid


def _disk(h, w, cu, cv, r):
    vv, uu = np.mgrid[0:h, 0:w]
    return ((uu - cu) ** 2 + (vv - cv) ** 2 <= r ** 2).astype(float)


def test_centroid_of_symmetric_disk_is_its_center():
    img = np.full((40, 60, 3), 0.8)
    m = _disk(40, 60, 31.3, 17.6, 3.2)
    img[m > 0] = (0.05, 0.1, 0.9)
    res = find_blob(blue_score(img), thr=0.3)
    assert res is not None
    assert np.allclose(res[0], [31.3, 17.6], atol=0.25)


def test_no_blob_returns_none_and_magenta_is_not_blue():
    img = np.full((20, 20, 3), 0.8)
    img[5:8, 5:8] = (0.9, 0.0, 0.8)  # magenta
    assert find_blob(blue_score(img), thr=0.3) is None
    res = window_centroid(magenta_score(img), (6, 6), 4, 0.3)
    assert np.allclose(res[0], [6, 6])


def test_window_centroid_uses_opencv_pixel_centers():
    s = np.zeros((10, 10))
    s[4, 7] = 1.0  # single pixel at column 7, row 4
    assert np.allclose(window_centroid(s, (7, 4), 2, 0.1)[0], [7.0, 4.0])


def test_load_recording(tmp_path):
    meta = {"image_size": [64, 48], "intrinsics_left": {"fx": 50, "fy": 50, "cx": 31.5, "cy": 23.5},
            "pose_left": {"R_wc": np.eye(3).tolist(), "t_wc": [1, 2, 3]},
            "pose_right": {"R_wc": np.eye(3).tolist(), "t_wc": [1.12, 2, 3]}, "court_m": [6.1, 12.19, 6.1]}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    (tmp_path / "depth").mkdir()
    d = np.full((48, 64), 4.0, dtype=np.float16)
    np.savez_compressed(tmp_path / "depth" / "0003.npz", depth=d)
    rec = load_recording(str(tmp_path))
    assert rec.intr.cx == 31.5 and rec.court.length == 12.19
    assert np.allclose(rec.pose_right.t_wc - rec.pose_left.t_wc, [0.12, 0, 0])
    assert rec.depth(3).shape == (48, 64) and rec.depth(3)[0, 0] == 4.0
