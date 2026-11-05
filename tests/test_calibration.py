import numpy as np
import pytest

from rwm.geometry.calibration import (build_dataset, calibrate_kabsch, calibrate_pnp, exp_so3, format_report,
                                      kabsch, leave_one_out_errors, load_landmarks, load_observations,
                                      log_so3, pose_error_vector, reprojection_errors, run_calibration,
                                      write_observations)
from rwm.geometry.court import CourtGeometry
from rwm.geometry.synthetic import (DEFAULT_INTRINSICS, back_wall_pose, nominal_landmarks,
                                    simulate_observations, write_landmarks_csv)

COURT = CourtGeometry(6.096, 12.192, 6.096)
INTR = DEFAULT_INTRINSICS
POSE = back_wall_pose(COURT)
LM = nominal_landmarks(COURT)


def _dataset(seed=0, **noise):
    obs = simulate_observations(POSE, INTR, LM, rng=np.random.default_rng(seed), **noise)
    ids = sorted(obs)
    return (ids, np.array([LM[i] for i in ids]), np.array([obs[i].uv for i in ids]),
            np.array([obs[i].xyz_cam for i in ids]))


# --------------------------------------------------------------- rotations

def test_log_exp_round_trip_including_near_pi():
    rng = np.random.default_rng(0)
    for _ in range(50):
        w = rng.normal(size=3)
        w *= rng.uniform(0.01, 3.1) / np.linalg.norm(w)
        assert exp_so3(log_so3(exp_so3(w))) == pytest.approx(exp_so3(w), abs=1e-9)
    R_pi = exp_so3(np.array([0.0, 0.0, np.pi]))
    assert exp_so3(log_so3(R_pi)) == pytest.approx(R_pi, abs=1e-9)


# ----------------------------------------------------------------- Kabsch

def test_kabsch_recovers_known_transform_exactly():
    rng = np.random.default_rng(1)
    R_true, t_true = exp_so3(np.array([2.0, -1.0, 0.5])), np.array([3.0, -2.0, 5.0])
    src = rng.uniform(-5, 5, (12, 3))
    R, t = kabsch(src, src @ R_true.T + t_true)
    assert R == pytest.approx(R_true, abs=1e-10) and t == pytest.approx(t_true, abs=1e-10)


def test_kabsch_always_returns_a_proper_rotation_even_for_mirrored_data():
    rng = np.random.default_rng(2)
    src = rng.uniform(-5, 5, (12, 3))
    mirrored = src * np.array([-1.0, 1.0, 1.0])
    R, t = kabsch(src, mirrored)
    assert np.linalg.det(R) == pytest.approx(1.0)
    assert np.sqrt(np.mean(np.sum((src @ R.T + t - mirrored) ** 2, axis=1))) > 0.5  # can't fit: residual exposes it


def test_kabsch_rejects_collinear_points():
    pts = np.outer(np.arange(5.0), [1, 2, 3])
    with pytest.raises(ValueError):
        kabsch(pts, pts)


# -------------------------------------------------------------------- PnP

def test_pnp_recovers_pose_from_noiseless_pixels():
    ids, world, pix, _ = _dataset(pixel_sigma=0.0)
    res = calibrate_pnp(world, pix, INTR, ids=ids)
    assert res.converged and res.rms < 1e-6
    assert res.pose.t_wc == pytest.approx(POSE.t_wc, abs=1e-7)
    assert res.pose.R_wc == pytest.approx(POSE.R_wc, abs=1e-8)


def test_pnp_rejects_coplanar_landmarks():
    ids, world, pix, _ = _dataset(pixel_sigma=0.0)
    front = np.array([i for i, w in enumerate(world) if w[1] == 0.0])  # front-wall plane only
    with pytest.raises(ValueError, match="NOT all on one plane"):
        calibrate_pnp(world[front], pix[front], INTR)


def test_mirrored_landmark_labels_are_detected():
    """The frame-handedness trap: label the x axis backwards and the calibration refuses
    (pixels alone cannot distinguish it from a camera behind the scene), and the depth-based
    fit cannot hide it in its residual."""
    ids, world, pix, cam = _dataset(pixel_sigma=0.5)
    mirrored = world * np.array([-1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="mirrored"):
        calibrate_pnp(mirrored, pix, INTR)
    assert calibrate_kabsch(mirrored, cam).rms > 5 * calibrate_kabsch(world, cam).rms


def test_leave_one_out_flags_a_blunder():
    ids, world, pix, _ = _dataset(pixel_sigma=0.5)
    world = world.copy()
    k = 5
    world[k] += np.array([0.0, 0.0, 0.30])  # one landmark measured 30 cm wrong
    loo = leave_one_out_errors(world, pix, INTR)
    assert np.argmax(loo) == k and loo[k] > 5 * np.median(loo)


def test_reported_covariance_is_statistically_consistent_nees():
    """If the covariance is right, the normalized error squared averages the number of
    parameters (6) over repeated noisy calibrations."""
    sigma, nees = 0.5, []
    for seed in range(300):
        ids, world, pix, _ = _dataset(seed=seed, pixel_sigma=sigma)
        res = calibrate_pnp(world, pix, INTR, pixel_sigma=sigma)
        e = pose_error_vector(res, POSE)
        nees.append(e @ np.linalg.solve(res.cov, e))
    assert 5.0 < np.mean(nees) < 7.2


def test_pixels_beat_depth_for_far_landmarks_monte_carlo():
    """The reason PnP is the primary estimator: depth noise grows with range squared."""
    err_pnp, err_kab = [], []
    for seed in range(200):
        ids, world, pix, cam = _dataset(seed=seed, pixel_sigma=0.5)
        err_pnp.append(np.linalg.norm(calibrate_pnp(world, pix, INTR).pose.t_wc - POSE.t_wc))
        err_kab.append(np.linalg.norm(calibrate_kabsch(world, cam).pose.t_wc - POSE.t_wc))
    assert np.median(err_pnp) < 0.5 * np.median(err_kab)


# ------------------------------------------------------------ files + driver

def test_loaders_skip_unmeasured_and_parse_holdout(tmp_path):
    p = tmp_path / "lm.csv"
    p.write_text("id,type,description,x_nominal_m,y_nominal_m,z_nominal_m,x_m,y_m,z_m,method,holdout\n"
                 "A,n,,0,0,0,0.001,0.002,0.003,laser,yes\n"
                 "B,n,,1,1,1,,,,,\n"
                 "C,n,,2,2,2,2,2,2,tape,\n")
    lms, skipped = load_landmarks(str(p))
    assert sorted(lms) == ["A", "C"] and skipped == ["B"]
    assert lms["A"].holdout and not lms["C"].holdout
    assert lms["A"].xyz == pytest.approx([0.001, 0.002, 0.003])
    lms_nom, skipped_nom = load_landmarks(str(p), use_nominal=True)
    assert "B" in lms_nom and skipped_nom == []


def test_end_to_end_files_to_report(tmp_path):
    obs = simulate_observations(POSE, INTR, LM, rng=np.random.default_rng(3), pixel_sigma=0.5)
    holdout = {"N02", "T06", "T11", "N10"}
    write_landmarks_csv(str(tmp_path / "landmarks.csv"), LM, holdout)
    write_observations(str(tmp_path / "observations.csv"), obs)
    assert len(load_observations(str(tmp_path / "observations.csv"))) == len(obs)

    res = run_calibration(str(tmp_path / "landmarks.csv"), str(tmp_path / "observations.csv"), INTR)
    assert set(res["holdout_ids"]) == holdout & set(obs)
    assert np.linalg.norm(res["pnp"].pose.t_wc - POSE.t_wc) < 0.1
    assert max(res["pnp_holdout_px"].values()) < 3.0
    report = format_report(res)
    assert "HOLD-OUT" in report and "PnP" in report and "Kabsch" in report
