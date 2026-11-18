"""End-to-end experiment on a rendered dataset (simulation only; no real-court data).

    python scripts/sim_experiment.py --data sim_out/data --out sim_out/results

E0  camera convention: rwm projection of the landmarks vs Blender's own projection.
E1  depth: rendered depth vs exact ray-to-court-box depth.
E2  calibration from the rendered image: tape crosses measured as color blobs, natural landmarks as
    simulated clicks; pixel PnP vs depth Kabsch, scored on hold-out landmarks.
E3  ball: detected pixel + rendered depth (+ ZED-style depth noise) -> 3D center vs ground truth.
E4  first-impact prediction from the first N frames vs ground truth: batch ballistic fit on depth-based
    3D points, and the EKF (pixels + depth, impacts through the court model) with its 95 % coverage.
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]  # works from any folder, with or without pip install -e .

from rwm.data.dataset import load_recording
from rwm.dynamics.collision import simulate
from rwm.dynamics.state import BallState
from rwm.estimation.filter import CHI2_2_95, CHI2_3_999, BallEKF, FilterConfig, in_plane_mahalanobis2
from rwm.geometry.calibration import calibrate_kabsch, calibrate_pnp, reprojection_errors
from rwm.geometry.projection import project_court_edges, project_world
from rwm.perception.blob import blue_score, find_blob, magenta_score, window_centroid

G = 9.81
SIGMA_D = 0.25      # disparity noise (px) for the ZED-style depth noise law -- assumed, not measured
SIGMA_CLICK = 0.5   # simulated clicking noise for natural landmarks (px)
SIGMA_PX = 1.0      # EKF pixel noise: detection error is ~0.5 px median but reaches a few px on blurred frames
SIGMA_ACCEL = 0.05  # EKF process noise (m/s^2): the rendered shots have no drag, so the matched value is small


def box_depth(rec, pixels):
    """Planar camera-Z where each pixel's ray first leaves the court box (exact geometry)."""
    rc = rec.intr.rays(pixels)
    d = rc @ rec.pose_left.R_wc.T
    c = rec.pose_left.t_wc
    hi = np.array([rec.court.width, rec.court.length, rec.court.height])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d > 0, (hi - c) / d, np.where(d < 0, -c / d, np.inf))
    return t.min(axis=1) * rc[:, 2]


def e0_convention(rec):
    gt = rec.read_csv("gt", "landmark_pixels.csv")
    lm = {r["id"]: np.array([float(r["x_m"]), float(r["y_m"]), float(r["z_m"])]) for r in rec.read_csv("landmarks.csv")}
    w, h = rec.image_size
    out = {}
    for cam, pose in (("left", rec.pose_left), ("right", rec.pose_right)):
        errs = []
        for r in gt:
            if r["camera"] != cam or float(r["depth"]) <= 0:
                continue
            pix, _ = project_world(pose, rec.intr, lm[r["id"]][None])
            if 0 <= pix[0, 0] < w and 0 <= pix[0, 1] < h:
                errs.append(np.hypot(*(pix[0] - [float(r["u"]), float(r["v"])])))
        out[cam] = {"n": len(errs), "max_px": float(np.max(errs))}
    return out


def e1_depth(rec, step=4):
    w, h = rec.image_size
    uu, vv = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
    pix = np.stack([uu.ravel(), vv.ravel()], 1).astype(float)
    dep = rec.depth(0)[vv.ravel(), uu.ravel()]
    exact = box_depth(rec, pix)
    rel = (dep - exact) / exact
    ok = np.isfinite(rel) & (np.abs(rel) < 0.02)  # drop pixels on raised fixtures/tape and edge pixels
    return {"n": int(ok.sum()), "outlier_fraction": float(1 - ok.mean()),
            "median_abs_mm": float(np.median(np.abs(dep - exact)[ok]) * 1e3),
            "p99_abs_rel": float(np.percentile(np.abs(rel[ok]), 99))}, rel[ok]


def e2_calibration(rec, rng):
    img = rec.image(0)
    dep = rec.depth(0)
    lm_rows = rec.read_csv("landmarks.csv")
    gt = {r["id"]: (float(r["u"]), float(r["v"]), float(r["depth"]))
          for r in rec.read_csv("gt", "landmark_pixels.csv") if r["camera"] == "left"}
    w, h = rec.image_size
    mag = magenta_score(img)
    ids, world, pix, cam_pts, hold, how = [], [], [], [], [], []
    for r in lm_rows:
        lid = r["id"]
        u, v, z = gt[lid]
        if z <= 0.3 or not (2 <= u < w - 2 and 2 <= v < h - 2):
            continue
        if r["type"] == "tape":  # measured from the image; the Blender pixel only seeds the window
            res = window_centroid(mag, (u, v), 10, 0.25)
            if res is None:
                continue
            uv = res[0]
            how.append("blob")
        else:                    # corners / line junctions: simulated clicks
            uv = np.array([u, v]) + rng.normal(0, SIGMA_CLICK, 2)
            how.append("click")
        zi = dep[int(round(uv[1])), int(round(uv[0]))]
        zi = zi + rng.normal(0, zi ** 2 * SIGMA_D / (rec.intr.fx * rec.meta["baseline_m"]))
        ids.append(lid)
        world.append([float(r["x_m"]), float(r["y_m"]), float(r["z_m"])])
        pix.append(uv)
        cam_pts.append(rec.intr.backproject(np.array([uv]), np.array([zi]))[0])
        hold.append(r["holdout"] == "1")
    world, pix, cam_pts, hold = map(np.array, (world, pix, cam_pts, hold))
    fit = ~hold
    pnp = calibrate_pnp(world[fit], pix[fit], rec.intr)
    kab = calibrate_kabsch(world[fit], cam_pts[fit])
    true_c = rec.pose_left.t_wc
    blob_err = [float(np.hypot(*(p - gt[i][:2]))) for i, p, m in zip(ids, pix, how) if m == "blob"]
    res = {"landmarks_used": len(ids), "holdout": [i for i, hh in zip(ids, hold) if hh],
           "tape_blob_vs_true_px": {"median": float(np.median(blob_err)), "max": float(np.max(blob_err))}}
    for name, c in (("pnp_pixels", pnp), ("kabsch_depth", kab)):
        rep = reprojection_errors(c.pose, rec.intr, world[hold], pix[hold])
        res[name] = {"camera_center_error_cm": float(np.linalg.norm(c.pose.t_wc - true_c) * 100),
                     "holdout_reproj_px_median": float(np.median(rep))}
    return res


def ball_track(rec):
    """Detected ball centers from the image and noise-free rendered depth (NaN where not found)."""
    gt = rec.read_csv("gt", "ball.csv")
    r_ball = rec.meta["ball_radius_m"]
    out = []
    for row in gt:
        f = int(row["frame"])
        res = find_blob(blue_score(rec.image(f)), thr=0.05, radius=8)
        if res is None:
            out.append((f, np.full(2, np.nan), np.full(3, np.nan)))
            continue
        uv = res[0]
        dep = rec.depth(f)
        v, u = int(round(uv[1])), int(round(uv[0]))
        z_surf = np.nanmin(dep[max(v - 4, 0):v + 5, max(u - 4, 0):u + 5])  # ball = nearest surface nearby
        ray = rec.intr.rays(uv[None])[0]
        dist = z_surf / ray[2] + r_ball  # front surface -> center along the viewing ray
        out.append((f, uv, rec.pose_left.to_world((ray * dist)[None])[0]))
    return out


def fit_ballistic(t, p):
    """Least-squares p(t) = p0 + v0 t - g t^2/2 e_z; returns state at t[-1]."""
    q = p.copy()
    q[:, 2] += 0.5 * G * t ** 2
    A = np.stack([np.ones_like(t), t], 1)
    coef, *_ = np.linalg.lstsq(A, q, rcond=None)
    p0, v0 = coef[0], coef[1]
    te = t[-1]
    return p0 + v0 * te + 0.5 * np.array([0, 0, -G]) * te ** 2, v0 + np.array([0, 0, -G]) * te


def predict_first_impact(rec, times, pts, e):
    p, v = fit_ballistic(times, pts)
    r = rec.meta["ball_radius_m"]
    p = np.clip(p, r + 1e-6, [rec.court.width - r - 1e-6, rec.court.length - r - 1e-6, rec.court.height - r - 1e-6])
    tr = simulate(BallState(p, v, r), rec.court, 3.0, restitution=e)
    ev = tr.events[0]
    return times[-1] + ev.time, ev.plane, ev.position


PLANE_AXIS = {"left_wall": 0, "right_wall": 0, "front_wall": 1, "back_wall": 1, "floor": 2, "ceiling": 2}


def run_ekf(rec, times, uv, zc):
    """EKF over the observed frames; returns (t, plane, position, covariance) of the predicted first contact."""
    cfg = FilterConfig(radius=rec.meta["ball_radius_m"], restitution=rec.meta["restitution"],
                       sigma_disp=SIGMA_D, baseline=rec.meta["baseline_m"], sigma_accel=SIGMA_ACCEL,
                       sigma_px=SIGMA_PX)
    ekf = BallEKF(rec.court, rec.pose_left, rec.intr, cfg)
    ekf.init(uv[0], zc[0], uv[1], zc[1], times[1] - times[0])
    rejected = 0
    for k in range(2, len(times)):
        ekf.predict(times[k] - times[k - 1])
        # gate outliers, but never more than two in a row (avoids locking out after a bad update)
        nis = ekf.update(ekf.measurement(uv[k], zc[k]), gate=CHI2_3_999 if rejected < 2 else None)
        rejected = rejected + 1 if nis > CHI2_3_999 and rejected < 2 else 0
    t, plane, pos, cov = ekf.impact_with_covariance()
    return times[-1] + t, plane, pos, cov


def e3_e4(rec, rng, n_list, seeds):
    gt = rec.read_csv("gt", "ball.csv")
    gt_p = np.array([[float(r[k]) for k in ("x", "y", "z")] for r in gt])
    gt_t = np.array([float(r["t"]) for r in gt])
    gt_uv = np.array([[float(r["u_blender"]), float(r["v_blender"])] for r in gt])
    ev0 = rec.read_csv("gt", "events.csv")[0]
    ev_t, ev_p = float(ev0["t"]), np.array([float(ev0[k]) for k in ("x", "y", "z")])
    e = rec.meta["restitution"]
    clean = ball_track(rec)
    det = np.array([np.all(np.isfinite(x[2])) for x in clean])
    uv = np.array([x[1] for x in clean])
    p_clean = np.array([x[2] for x in clean])
    pre = det & (gt_t < ev_t)
    rng_cam = np.linalg.norm(gt_p - rec.pose_left.t_wc, axis=1)
    e3 = {"frames": len(gt), "detected": int(det.sum()),
          "pixel_err_px_median": float(np.nanmedian(np.linalg.norm(uv - gt_uv, axis=1))),
          "center_err_cm_noise_free_median": float(np.nanmedian(np.linalg.norm(p_clean - gt_p, axis=1)) * 100)}
    sig = SIGMA_D / (rec.intr.fx * rec.meta["baseline_m"])
    idx = np.where(pre)[0]
    e4 = {"first_event": ev0["plane"], "t_event": ev_t, "frames_before_event": int(len(idx)), "by_n": {}}
    for n in n_list:
        if n > len(idx) or n < 3:
            continue
        sel = idx[:n]
        rows = {"oracle_gt": [], "det_no_noise": [], "det_zed_noise": [], "ekf_zed_noise": []}
        rows["oracle_gt"].append(predict_first_impact(rec, gt_t[sel], gt_p[sel], e))
        rows["det_no_noise"].append(predict_first_impact(rec, gt_t[sel], p_clean[sel], e))
        for _ in range(seeds):
            p_noisy = p_clean[sel].copy()
            for k, j in enumerate(sel):  # depth noise along each viewing ray
                ray_w = p_clean[j] - rec.pose_left.t_wc
                dist = np.linalg.norm(ray_w)
                z_c = rec.pose_left.to_camera(p_clean[j][None])[0, 2]
                p_noisy[k] += ray_w / dist * rng.normal(0, z_c ** 2 * sig) * dist / z_c
            rows["det_zed_noise"].append(predict_first_impact(rec, gt_t[sel], p_noisy, e))
            zc = rec.pose_left.to_camera(p_noisy)[:, 2]  # same noise draw, as the measured center depth
            rows["ekf_zed_noise"].append(run_ekf(rec, gt_t[sel], uv[sel], zc))
        e4["by_n"][n] = {k: {"pos_err_cm_median": float(np.median([np.linalg.norm(x[2] - ev_p) for x in v]) * 100),
                             "time_err_ms_median": float(np.median([abs(x[0] - ev_t) for x in v]) * 1e3),
                             "plane_correct": float(np.mean([x[1] == ev0["plane"] for x in v]))}
                         for k, v in rows.items()}
        ekf_rows = rows["ekf_zed_noise"]
        e4["by_n"][n]["ekf_zed_noise"]["coverage_95"] = float(np.mean(
            [x[1] == ev0["plane"] and in_plane_mahalanobis2(x[2] - ev_p, x[3], PLANE_AXIS[ev0["plane"]]) <= CHI2_2_95
             for x in ekf_rows]))
    return e3, e4, (rng_cam[det], np.linalg.norm(p_clean - gt_p, axis=1)[det] * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--n", type=int, nargs="*", default=[3, 5, 8, 12, 16, 20])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    calib = load_recording(os.path.join(a.data, "calib"))
    results = {"label": "SIMULATION ONLY (Blender render of the court model); not validated on a real court",
               "E0_convention": e0_convention(calib)}
    results["E1_depth"], _ = e1_depth(calib)
    results["E2_calibration"] = e2_calibration(calib, rng)
    shots = sorted(d for d in os.listdir(a.data) if d != "calib" and os.path.isfile(os.path.join(a.data, d, "meta.json")))
    results["E3_ball"], results["E4_impact"], curves, tracks = {}, {}, {}, {}
    for s in shots:
        rec = load_recording(os.path.join(a.data, s))
        results["E3_ball"][s], results["E4_impact"][s], curves[s] = e3_e4(rec, rng, a.n, a.seeds)
        tracks[s] = np.array([x[1] for x in ball_track(rec)])
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    ax[0].imshow(calib.image(0))
    for seg in project_court_edges(calib.court, calib.pose_left, calib.intr):
        ax[0].plot(seg[:, 0], seg[:, 1], color="yellow", lw=0.8)
    for s, uv in tracks.items():
        ax[0].plot(uv[:, 0], uv[:, 1], ".", ms=2, label=s)
    w, h = calib.image_size
    ax[0].set_xlim(0, w); ax[0].set_ylim(h, 0); ax[0].axis("off")
    ax[0].set_title("(a) ZED left view: rwm court overlay, detected ball", loc="left", fontsize=9)
    for s, (r, err) in curves.items():
        ax[1].plot(r, err, ".", ms=4, label=s)
    ax[1].set_xlabel("range to camera (m)"); ax[1].set_ylabel("3D center error (cm)")
    ax[1].set_title("(b) ball center, noise-free depth", loc="left"); ax[1].legend(frameon=False)
    for s in shots:
        by = results["E4_impact"][s]["by_n"]
        ns = sorted(int(k) for k in by)
        ln, = ax[2].plot(ns, [by[n]["det_zed_noise"]["pos_err_cm_median"] for n in ns], "o-", label=f"{s}")
        ax[2].plot(ns, [by[n]["ekf_zed_noise"]["pos_err_cm_median"] for n in ns], "s--", color=ln.get_color(), ms=3)
    ax[2].set_yscale("log"); ax[2].set_xlabel("frames observed before first impact")
    ax[2].set_ylabel("first-impact position error (cm)")
    ax[2].set_title("(c) prediction: batch fit (solid) vs EKF (dashed)", loc="left", fontsize=9)
    ax[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "sim_results.png"), dpi=150)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
