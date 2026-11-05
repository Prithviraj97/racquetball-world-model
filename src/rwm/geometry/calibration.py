"""
Camera-to-court calibration: estimate where the fixed camera sits in the
court frame, from landmarks with measured world coordinates.

Two independent estimators over the same landmarks:

  * calibrate_pnp     -- uses the landmarks' PIXEL positions (2D-3D, "PnP"):
                         DLT initialisation + Levenberg-Marquardt on reprojection
                         error, with a covariance from the final Jacobian.
  * calibrate_kabsch  -- uses stereo-DEPTH camera-frame points (3D-3D rigid
                         registration, Kabsch/SVD).

Why both: stereo depth error grows with range squared, so far landmarks are
better located by pixels than by depth. Hold-out landmarks (never used in a
fit) are scored identically for both, by reprojection error in pixels.

Pose convention and frames: see rwm.geometry.projection and docs/ARCHITECTURE.md.
Internally the PnP solver works with the world->camera transform
X_c = R_cw X_w + t_cw and perturbs the rotation on the left, R <- exp(dw) R,
which stays well conditioned for any camera orientation (a rotation-vector
parameterisation is singular near 180 degrees, which is exactly where a
back-wall camera looking at the front wall lives).
"""

import csv
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from rwm.geometry.projection import CameraIntrinsics, CameraPose, project_world


# ----------------------------------------------------------------- rotations

def skew(w: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def exp_so3(w: np.ndarray) -> np.ndarray:
    ang = np.linalg.norm(w)
    if ang < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / ang)
    return np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)


def log_so3(R: np.ndarray) -> np.ndarray:
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.arccos(cos)
    s = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if ang < 1e-8:
        return 0.5 * s
    if np.pi - ang < 1e-3:  # near 180 degrees: take the axis from the symmetric part
        A = (R + R.T) / 2.0 - cos * np.eye(3)
        i = int(np.argmax(np.diag(A)))
        a = A[:, i] / np.linalg.norm(A[:, i])
        if np.dot(a, s) < 0:
            a = -a
        return ang * a
    return ang / (2.0 * np.sin(ang)) * s


# ------------------------------------------------------------- data loading

_TRUE = {"1", "true", "yes", "y", "x"}


@dataclass
class Landmark:
    id: str
    xyz: np.ndarray            # measured world coordinates (m)
    holdout: bool = False


@dataclass
class Observation:
    id: str
    uv: np.ndarray                      # pixel (u, v)
    xyz_cam: Optional[np.ndarray] = None  # depth-derived camera-frame point (m), if available


def _f(s: str) -> Optional[float]:
    s = (s or "").strip()
    return float(s) if s else None


def load_landmarks(path: str, use_nominal: bool = False) -> Tuple[Dict[str, Landmark], List[str]]:
    """Read landmarks.csv. Rows whose measured x_m,y_m,z_m are blank are skipped
    (returned in the second value) unless use_nominal=True, which falls back to
    the *_nominal_m columns."""
    out, skipped = {}, []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            xyz = [_f(row.get(k)) for k in ("x_m", "y_m", "z_m")]
            if None in xyz and use_nominal:
                xyz = [_f(row.get(k)) for k in ("x_nominal_m", "y_nominal_m", "z_nominal_m")]
            if None in xyz:
                skipped.append(row["id"])
                continue
            out[row["id"]] = Landmark(row["id"], np.array(xyz, dtype=float),
                                      (row.get("holdout") or "").strip().lower() in _TRUE)
    return out, skipped


def load_observations(path: str) -> Dict[str, Observation]:
    """Read observations.csv: id,u,v[,Xc,Yc,Zc,...]. Rows without u,v are ignored."""
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            u, v = _f(row.get("u")), _f(row.get("v"))
            if u is None or v is None:
                continue
            xc = [_f(row.get(k)) for k in ("Xc", "Yc", "Zc")]
            out[row["id"]] = Observation(row["id"], np.array([u, v]),
                                         None if None in xc else np.array(xc, dtype=float))
    return out


def write_observations(path: str, obs: Dict[str, Observation]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "u", "v", "Xc", "Yc", "Zc", "image", "notes"])
        for o in obs.values():
            xc = ["", "", ""] if o.xyz_cam is None else [f"{x:.6f}" for x in o.xyz_cam]
            w.writerow([o.id, f"{o.uv[0]:.3f}", f"{o.uv[1]:.3f}", *xc, "", ""])


@dataclass
class Dataset:
    ids: List[str]
    world: np.ndarray      # (N,3)
    pixels: np.ndarray     # (N,2)
    cam: np.ndarray        # (N,3), NaN rows where no depth point
    holdout: np.ndarray    # (N,) bool

    def subset(self, mask: np.ndarray) -> "Dataset":
        return Dataset([i for i, m in zip(self.ids, mask) if m], self.world[mask],
                       self.pixels[mask], self.cam[mask], self.holdout[mask])


def build_dataset(landmarks: Dict[str, Landmark], observations: Dict[str, Observation]) -> Dataset:
    ids = sorted(set(landmarks) & set(observations))
    return Dataset(
        ids,
        np.array([landmarks[i].xyz for i in ids]).reshape(-1, 3),
        np.array([observations[i].uv for i in ids]).reshape(-1, 2),
        np.array([observations[i].xyz_cam if observations[i].xyz_cam is not None
                  else [np.nan] * 3 for i in ids]).reshape(-1, 3),
        np.array([landmarks[i].holdout for i in ids], dtype=bool))


# ------------------------------------------------------------------- results

@dataclass
class CalibrationResult:
    method: str
    pose: CameraPose
    ids: List[str]
    rms: float                    # px for "pnp", metres for "kabsch"
    unit: str
    cov: Optional[np.ndarray] = None          # 6x6 for [dw (rad, camera frame), t_cw (m)]
    center_std: Optional[np.ndarray] = None   # (3,) 1-sigma camera-center uncertainty, world axes (m)
    converged: bool = True


def reprojection_errors(pose: CameraPose, intr: CameraIntrinsics,
                        world: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    pix, z = project_world(pose, intr, world)
    err = np.linalg.norm(pix - pixels, axis=1)
    return np.where(z > 0, err, np.inf)


# ------------------------------------------------------------------- Kabsch

def kabsch(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Least-squares rigid transform with dst ~ R @ src + t (proper rotation, no scale)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    H = (src - cs).T @ (dst - cd)
    U, S, Vt = np.linalg.svd(H)
    if S[1] < 1e-9 * max(S[0], 1e-30):
        raise ValueError("points are (nearly) collinear; rotation is not determined")
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cd - R @ cs


def calibrate_kabsch(world: np.ndarray, cam: np.ndarray, ids: Optional[List[str]] = None) -> CalibrationResult:
    """Pose from depth-derived camera-frame points: world ~ R_wc @ cam + t_wc."""
    ok = ~np.isnan(cam).any(axis=1)
    if ok.sum() < 3:
        raise ValueError("need at least 3 landmarks with depth-derived camera-frame points")
    R, t = kabsch(cam[ok], world[ok])
    res = np.linalg.norm(cam[ok] @ R.T + t - world[ok], axis=1)
    used = [i for i, k in zip(ids or range(len(ok)), ok) if k]
    return CalibrationResult("kabsch", CameraPose(R, t), used,
                             float(np.sqrt(np.mean(res ** 2))), "m")


# ---------------------------------------------------------------------- PnP

def _dlt_pose(world: np.ndarray, pixels: np.ndarray, intr: CameraIntrinsics):
    """Initial world->camera pose by Direct Linear Transform (needs non-coplanar points)."""
    centered = world - world.mean(axis=0)
    sv = np.linalg.svd(centered, compute_uv=False)
    if len(world) < 6 or sv[2] < 1e-3 * sv[0]:
        raise ValueError("PnP needs at least 6 landmarks that are NOT all on one plane; "
                         "add landmarks on a second wall or the floor")
    xn = (pixels - [intr.cx, intr.cy]) / [intr.fx, intr.fy]
    rows = []
    for (X, Y, Z), (x, y) in zip(world, xn):
        h = np.array([X, Y, Z, 1.0])
        rows.append(np.concatenate([h, np.zeros(4), -x * h]))
        rows.append(np.concatenate([np.zeros(4), h, -y * h]))
    P = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 4)
    if np.linalg.det(P[:, :3]) < 0:
        P = -P
    U, S, Vt = np.linalg.svd(P[:, :3])
    R = U @ Vt
    t = P[:, 3] / S.mean()
    if np.median((world @ R.T + t)[:, 2]) <= 0:
        raise ValueError("landmarks come out behind the camera: the world coordinates are probably mirrored "
                         "(left-handed labeling; see the frame convention in docs/ARCHITECTURE.md) or "
                         "landmark ids are matched to the wrong pixels")
    return R, t


def _residuals_jac(R, t, world, pixels, intr):
    Xc = world @ R.T + t
    z = Xc[:, 2]
    pred = np.stack([intr.fx * Xc[:, 0] / z + intr.cx, intr.fy * Xc[:, 1] / z + intr.cy], axis=1)
    r = (pred - pixels).ravel()
    n = len(world)
    J = np.zeros((2 * n, 6))
    RX = world @ R.T
    for i in range(n):
        x, y, zi = Xc[i]
        dproj = np.array([[intr.fx / zi, 0.0, -intr.fx * x / zi ** 2],
                          [0.0, intr.fy / zi, -intr.fy * y / zi ** 2]])
        J[2 * i:2 * i + 2, :3] = dproj @ (-skew(RX[i]))
        J[2 * i:2 * i + 2, 3:] = dproj
    return r, J


def _center_from_params(R0, dw, t):
    return -(exp_so3(dw) @ R0).T @ t


def calibrate_pnp(world: np.ndarray, pixels: np.ndarray, intr: CameraIntrinsics,
                  pixel_sigma: Optional[float] = None, ids: Optional[List[str]] = None,
                  max_iter: int = 100) -> CalibrationResult:
    """Pose from landmark pixels (2D-3D). pixel_sigma: known measurement noise in
    pixels; if None it is estimated from the residuals (needs N >= 4)."""
    world, pixels = np.asarray(world, float), np.asarray(pixels, float)
    R, t = _dlt_pose(world, pixels, intr)

    lam, converged = 1e-3, False
    r, J = _residuals_jac(R, t, world, pixels, intr)
    cost = r @ r
    for _ in range(max_iter):
        A, g = J.T @ J, J.T @ r
        step = np.linalg.solve(A + lam * np.diag(np.diag(A)), -g)
        R_new, t_new = exp_so3(step[:3]) @ R, t + step[3:]
        r_new, J_new = _residuals_jac(R_new, t_new, world, pixels, intr)
        if r_new @ r_new < cost:
            R, t, r, J, cost, lam = R_new, t_new, r_new, J_new, r_new @ r_new, max(lam / 3.0, 1e-12)
            if np.linalg.norm(step) < 1e-10:
                converged = True
                break
        else:
            lam *= 4.0
            if lam > 1e12:
                break
    if (world @ R.T + t)[:, 2].min() <= 0:
        raise ValueError("fit places some landmarks behind the camera; check labels and measurements")
    n = len(world)
    sigma2 = pixel_sigma ** 2 if pixel_sigma is not None else cost / max(2 * n - 6, 1)
    cov = sigma2 * np.linalg.inv(J.T @ J)

    # propagate to the camera center (world axes) with a numerical Jacobian
    p0, h = np.zeros(6), 1e-6
    Jc = np.zeros((3, 6))
    for k in range(6):
        d = np.zeros(6); d[k] = h
        a, b = p0 + d, p0 - d
        Jc[:, k] = (_center_from_params(R, a[:3], t + a[3:]) - _center_from_params(R, b[:3], t + b[3:])) / (2 * h)
    center_std = np.sqrt(np.diag(Jc @ cov @ Jc.T))

    pose = CameraPose(R.T, -R.T @ t)
    return CalibrationResult("pnp", pose, ids or list(range(n)),
                             float(np.sqrt(cost / (2 * n))), "px", cov, center_std, converged)


def pose_error_vector(est: CalibrationResult, true_pose: CameraPose) -> np.ndarray:
    """[dw (camera frame, rad), dt_cw (m)] of an estimate relative to a true pose,
    in the same parameterisation as CalibrationResult.cov."""
    R_est, R_true = est.pose.R_wc.T, true_pose.R_wc.T
    t_est, t_true = -R_est @ est.pose.t_wc, -R_true @ true_pose.t_wc
    return np.concatenate([log_so3(R_est @ R_true.T), t_est - t_true])


def leave_one_out_errors(world, pixels, intr) -> np.ndarray:
    """Predicted-reprojection error of each landmark when it is left out of the fit.
    A single large value points at a mislabeled or mis-measured landmark."""
    n = len(world)
    out = np.zeros(n)
    for i in range(n):
        m = np.arange(n) != i
        pose = calibrate_pnp(world[m], pixels[m], intr).pose
        out[i] = reprojection_errors(pose, intr, world[i:i + 1], pixels[i:i + 1])[0]
    return out


# -------------------------------------------------------------------- driver

def run_calibration(landmarks_csv: str, observations_csv: str, intr: CameraIntrinsics) -> dict:
    """Load files, fit with both methods on the non-hold-out landmarks, score hold-outs."""
    landmarks, skipped = load_landmarks(landmarks_csv)
    ds = build_dataset(landmarks, load_observations(observations_csv))
    fit, hold = ds.subset(~ds.holdout), ds.subset(ds.holdout)
    results = {"dataset": ds, "skipped": skipped, "fit_ids": fit.ids, "holdout_ids": hold.ids}

    results["pnp"] = calibrate_pnp(fit.world, fit.pixels, intr, ids=fit.ids)
    results["loo"] = dict(zip(fit.ids, leave_one_out_errors(fit.world, fit.pixels, intr)))
    try:
        results["kabsch"] = calibrate_kabsch(fit.world, fit.cam, fit.ids)
    except ValueError as e:
        results["kabsch_error"] = str(e)
    for key in ("pnp", "kabsch"):
        if key in results and len(hold.ids):
            results[key + "_holdout_px"] = dict(zip(
                hold.ids, reprojection_errors(results[key].pose, intr, hold.world, hold.pixels)))
    return results


def format_report(res: dict) -> str:
    L = ["CALIBRATION REPORT", "=" * 60,
         f"landmarks used in fit: {len(res['fit_ids'])}   hold-out: {len(res['holdout_ids'])}   "
         f"unmeasured (skipped): {len(res['skipped'])}"]
    p = res["pnp"]
    L += ["", "PnP (pixels)", "-" * 60,
          f"converged: {p.converged}   fit RMS reprojection: {p.rms:.3f} px",
          "camera center (court frame, m): " + np.array2string(p.pose.t_wc, precision=3),
          "  1-sigma (m):                  " + np.array2string(p.center_std, precision=3)]
    if res["loo"]:
        worst = sorted(res["loo"].items(), key=lambda kv: -kv[1])[:3]
        L.append("largest leave-one-out errors (px): " + ", ".join(f"{k}={v:.1f}" for k, v in worst))
    if "kabsch" in res:
        k = res["kabsch"]
        L += ["", "Kabsch (stereo depth)", "-" * 60,
              f"fit RMS residual: {k.rms * 100:.1f} cm",
              "camera center (court frame, m): " + np.array2string(k.pose.t_wc, precision=3)]
        d = np.linalg.norm(k.pose.t_wc - p.pose.t_wc)
        L.append(f"distance between the two camera-center estimates: {d * 100:.1f} cm")
    else:
        L += ["", f"Kabsch skipped: {res.get('kabsch_error')}"]
    if res["holdout_ids"]:
        L += ["", "HOLD-OUT reprojection error (px)", "-" * 60]
        for key, name in (("pnp_holdout_px", "PnP"), ("kabsch_holdout_px", "Kabsch")):
            if key in res:
                v = np.array(list(res[key].values()))
                L.append(f"{name:7s} mean {v.mean():6.2f}   max {v.max():6.2f}   "
                         + "  ".join(f"{i}:{e:.1f}" for i, e in res[key].items()))
    else:
        L += ["", "No landmarks flagged hold-out: no honest accuracy estimate available."]
    return "\n".join(L)
