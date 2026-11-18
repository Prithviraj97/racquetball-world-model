"""
Regenerate every figure and number quoted in report.tex from the rwm code.

    python report/make_figures.py

Writes report/figures/*.pdf and report/figures/numbers.json. All results are
from simulation / independent-implementation checks, not real-court data.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from rwm.dynamics.collision import simulate
from rwm.dynamics.reference_sim import BruteForceReference
from rwm.dynamics.state import BallState
from rwm.geometry.calibration import calibrate_kabsch, calibrate_pnp, pose_error_vector, reprojection_errors
from rwm.geometry.court import CourtGeometry
from rwm.geometry.projection import court_edges
from rwm.geometry.synthetic import (DEFAULT_INTRINSICS, back_wall_pose, nominal_landmarks,
                                    simulate_observations)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
TEAL, ORANGE, GRAY = "#2E6F60", "#B4572D", "0.45"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 8.5,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
G, E = 9.81, 0.9
COURT = CourtGeometry(6.096, 12.192, 6.096)
INTR = DEFAULT_INTRINSICS
POSE = back_wall_pose(COURT)
LM = nominal_landmarks(COURT)
NUM = {}


def box_edges(lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    c = {(i, j, k): np.array([[lo[0], hi[0]][i], [lo[1], hi[1]][j], [lo[2], hi[2]][k]])
         for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    out = []
    for (i, j, k), p in c.items():
        for ax in range(3):
            idx = [i, j, k]
            if idx[ax] == 0:
                idx[ax] = 1
                out.append((p, c[tuple(idx)]))
    return out


# ---------------------------------------------------------------- Fig 1: court
def fig_court():
    fig = plt.figure(figsize=(6.4, 4.0))
    ax = fig.add_subplot(111, projection="3d")
    for a, b in court_edges(COURT):
        ax.plot(*zip(a, b), color="0.25", lw=1.0)
    rv = 0.45  # exaggerated inset for visibility (true r = 2.86 cm)
    for a, b in box_edges([rv] * 3, [COURT.width - rv, COURT.length - rv, COURT.height - rv]):
        ax.plot(*zip(a, b), color=TEAL, lw=0.7, ls="--")
    cam = POSE.t_wc
    ax.scatter(*cam, color=ORANGE, s=40, marker="^", zorder=5)
    for c in ([0, 0, 0], [COURT.width, 0, 0], [0, 0, COURT.height], [COURT.width, 0, COURT.height]):
        ax.plot(*zip(cam, c), color=ORANGE, lw=0.6, ls=":")
    vis = simulate_observations(POSE, INTR, LM, pixel_sigma=0.0)
    for lid, p in LM.items():
        seen = lid in vis
        ax.scatter(*p, s=14 if seen else 10, marker="s" if lid[0] == "N" else "o",
                   color=TEAL if lid[0] == "N" else ORANGE, alpha=1.0 if seen else 0.25,
                   edgecolor="none", zorder=4)
    ax.text(*(cam + np.array([0.0, 0.5, 0.45])), "camera", color=ORANGE, fontsize=8.5, ha="left")
    ax.text(0, -0.8, -0.1, "origin", fontsize=8.5, ha="right")
    for vec, lab in (([2.0, 0, 0], "x"), ([0, 2.0, 0], "y"), ([0, 0, 2.0], "z")):
        ax.quiver(0, 0, 0, *vec, color="k", arrow_length_ratio=0.15, lw=1.2)
        ax.text(*(np.array(vec) * 1.18), lab, fontsize=9, ha="center")
    ax.text(COURT.width / 2, 0, COURT.height + 0.35, "front wall", fontsize=8.5, ha="center")
    ax.text(COURT.width / 2, COURT.length, COURT.height + 0.35, "back wall", fontsize=8.5, ha="center")
    ax.set_box_aspect((COURT.width, COURT.length, COURT.height))
    ax.view_init(elev=17, azim=-62)
    ax.set_axis_off()
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=TEAL, ls="--", lw=0.8, label=r"inset box $B_r$ (r exaggerated)"),
                       Line2D([], [], marker="s", color=TEAL, ls="", ms=4, label="natural landmark"),
                       Line2D([], [], marker="o", color=ORANGE, ls="", ms=4, label="tape cross"),
                       Line2D([], [], marker="^", color=ORANGE, ls="", ms=5, label="camera (pose A)")],
              loc="lower center", frameon=False, bbox_to_anchor=(0.5, -0.04), ncol=2)
    fig.savefig(os.path.join(OUT, "court3d.pdf"), bbox_inches="tight")
    plt.close(fig)
    NUM["landmarks_total"], NUM["landmarks_visible_poseA"] = len(LM), len(vis)
    NUM["not_visible_poseA"] = sorted(set(LM) - set(vis))


# ------------------------------------------------------------- Fig 2: pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.set_xlim(0, 10); ax.set_ylim(-0.2, 4.9); ax.axis("off")

    def box(x, y, w, h, text, ec=TEAL, fc="#E3EEEA", ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    ec=ec, fc=fc, lw=1.0, ls=ls))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(p, q, ls="-", color="0.2", label=None, off=(0, 0.12)):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=0.9, color=color, ls=ls,
                                                        shrinkA=0, shrinkB=0))
        if label:
            ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], label, fontsize=7.5, ha="center", color=color)

    box(0.1, 3.5, 2.2, 1.0, "Sources\nZED 2i / Blender\n(planned)", ec=GRAY, fc="0.94", ls="--")
    box(2.9, 3.5, 1.9, 1.0, "Dataset layout\nimages, depth, GT\n(planned)", ec=ORANGE, fc="#F7E9E1", ls="--")
    box(5.4, 3.5, 1.9, 1.0, "Calibration\nPnP + Kabsch")
    box(7.9, 3.5, 1.9, 1.0, "Court model\nplanes, inset box")
    box(0.1, 1.6, 2.2, 1.0, "Ball detections\npixels (+ depth)\n(planned)", ec=ORANGE, fc="#F7E9E1", ls="--")
    box(2.9, 1.6, 1.9, 1.0, "World-frame ball\nstate (ray $\\cap$ plane)")
    box(5.4, 1.6, 1.9, 1.0, "Impact predictor\nevent-driven")
    box(7.9, 1.6, 1.9, 1.0, "Estimator\n(planned)", ec=ORANGE, fc="#F7E9E1", ls="--")
    box(5.4, -0.15, 1.9, 0.8, "Reference simulator\n(validator only)", ec=GRAY, fc="0.94", ls="--")
    arrow((2.3, 4.0), (2.9, 4.0)); arrow((4.8, 4.0), (5.4, 4.0)); arrow((7.3, 4.0), (7.9, 4.0))
    arrow((1.2, 3.5), (1.2, 2.6)); arrow((2.3, 2.1), (2.9, 2.1)); arrow((4.8, 2.1), (5.4, 2.1))
    arrow((7.3, 2.1), (7.9, 2.1))
    arrow((5.8, 3.5), (4.5, 2.6), label="pose $(R,t)$", off=(0.35, 0.1))
    arrow((8.3, 3.5), (7.0, 2.6), label="planes", off=(0.4, 0.1))
    arrow((6.35, 0.65), (6.35, 1.6), ls="--", color=GRAY, label="cross-check", off=(0.55, -0.05))
    fig.savefig(os.path.join(OUT, "pipeline.pdf"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------ Fig 3: solver validation
def fig_solver():
    start = BallState(np.array([2.0, 9.0, 1.5]), np.array([7.0, -16.0, 2.0]))
    dur, dt = 1.5, 2e-5
    traj = simulate(start, COURT, dur, gravity=G, restitution=E)
    ref = BruteForceReference(COURT, gravity=G, restitution=E, dt=dt)
    times, pos, _ = ref.simulate(start, dur)
    idx = np.arange(0, len(times) - 2, 250)
    resid = np.array([np.linalg.norm(traj.state_at(times[i])[0] - pos[i]) for i in idx]) * 1000
    NUM["oblique_events"] = [(e.plane, round(float(e.time), 4)) for e in traj.events]
    NUM["oblique_resid_max_mm"], NUM["oblique_resid_median_mm"] = float(resid.max()), float(np.median(resid))
    NUM["oblique_dt"] = dt

    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6), gridspec_kw=dict(hspace=0.45, wspace=0.42))
    ax = axs[0, 0]
    ts = np.linspace(0, dur - 1e-6, 1500)
    P = traj.positions_at(ts)
    ax.add_patch(plt.Rectangle((0, 0), COURT.width, COURT.length, fill=False, ec="0.3", lw=1))
    ax.plot(P[:, 0], P[:, 1], color=TEAL, lw=1.2, label="closed-form solver")
    sel = np.arange(0, len(times), 2500)
    ax.plot(pos[sel, 0], pos[sel, 1], ".", color=ORANGE, ms=3, label=r"brute force ($\Delta t=2\!\times\!10^{-5}$ s)")
    for e in traj.events:
        ax.plot(e.position[0], e.position[1], marker="v" if e.plane == "floor" else "s", color="k", ms=4)
    ax.plot(*start.position[:2], "o", color="k", ms=4, mfc="w")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")
    ax.set_title("(a) plan view of the shot", loc="left")

    ax = axs[0, 1]
    ax.plot(times[idx], resid, color=TEAL, lw=0.9)
    for e in traj.events:
        ax.axvline(e.time, color="0.7", lw=0.6, zorder=0)
    ax.set_xlabel("t (s)"); ax.set_ylabel("|solver $-$ brute force| (mm)")
    ax.set_title("(b) solver vs. brute force", loc="left")

    ax = axs[1, 0]
    dts = np.array([8e-4, 4e-4, 2e-4, 1e-4, 5e-5, 2.5e-5])
    errs = []
    for d in dts:
        r = BruteForceReference(COURT, gravity=G, restitution=E, dt=d)
        t_, p_, _ = r.simulate(BallState(np.array([3.0, 6.0, 2.0]), np.zeros(3)), 0.5)
        errs.append(abs(p_[-1][2] - (2.0 - 0.5 * G * t_[-1] ** 2)))
    errs = np.array(errs)
    slope = np.polyfit(np.log(dts), np.log(errs), 1)[0]
    NUM["reference_convergence_slope"] = float(slope)
    ax.loglog(dts, errs, "o-", color=TEAL, ms=3, lw=1, label="measured")
    ax.loglog(dts, errs[-1] * dts / dts[-1], "--", color=GRAY, lw=0.8, label="slope 1")
    ax.set_xlabel(r"time step $\Delta t$ (s)"); ax.set_ylabel("position error at $t{=}0.5$ s (m)")
    ax.set_title(f"(c) reference convergence (slope {slope:.2f})", loc="left")
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(frameon=False, fontsize=8)

    ax = axs[1, 1]
    e2, h = 0.8, 2.0 - BallState(np.zeros(3), np.zeros(3)).radius
    v1 = np.sqrt(2 * G * h)
    T = [v1 / G]
    for n in range(1, 10):
        T.append(T[-1] + 2 * e2 ** n * v1 / G)
    T = np.array(T)
    drop = BallState(np.array([3.0, 6.0, 2.0]), np.zeros(3))
    ts_solver = np.array([ev.time for ev in simulate(drop, COURT, 30.0, gravity=G, restitution=e2).events[:10]])
    rb = BruteForceReference(COURT, gravity=G, restitution=e2, dt=1e-4)
    _, _, bev = rb.simulate(drop, T[-1] + 0.2)
    ts_brute = np.array([ev.time for ev in bev[:10]])
    err_s, err_b = np.abs(ts_solver - T), np.abs(ts_brute - T)
    NUM["drift_solver_max_s"], NUM["drift_brute_final_s"] = float(err_s.max()), float(err_b[-1])
    n = np.arange(1, 11)
    ax.semilogy(n, np.maximum(err_s, 1e-17), "o-", color=TEAL, ms=3, lw=1, label="closed-form solver")
    ax.semilogy(n, err_b, "s-", color=ORANGE, ms=3, lw=1, label=r"brute force ($\Delta t=10^{-4}$ s)")
    ax.set_xlabel("bounce number"); ax.set_ylabel("impact-time error vs. series (s)")
    ax.set_title("(d) impact times over ten bounces", loc="left"); ax.legend(frameon=False, fontsize=8, loc="center right"); ax.set_ylim(1e-18, 1e-1)
    fig.savefig(os.path.join(OUT, "solver_validation.pdf"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------- Fig 4: calibration validation
def fig_calibration():
    f, B, sd, sp = INTR.fx, 0.12, 0.25, 0.5
    holdout = {"N02", "T06", "T11", "N10"}
    cp, ck, nees, hp, hk = [], [], [], [], []
    for seed in range(300):
        obs = simulate_observations(POSE, INTR, LM, rng=np.random.default_rng(seed), pixel_sigma=sp,
                                    disparity_sigma=sd, baseline=B)
        ids = sorted(obs)
        fit = [i for i in ids if i not in holdout]
        hold = [i for i in ids if i in holdout]
        W = np.array([LM[i] for i in fit]); P = np.array([obs[i].uv for i in fit]); C = np.array([obs[i].xyz_cam for i in fit])
        res = calibrate_pnp(W, P, INTR, pixel_sigma=sp)
        kab = calibrate_kabsch(W, C)
        cp.append(np.linalg.norm(res.pose.t_wc - POSE.t_wc)); ck.append(np.linalg.norm(kab.pose.t_wc - POSE.t_wc))
        e = pose_error_vector(res, POSE)
        nees.append(e @ np.linalg.solve(res.cov, e))
        Wh = np.array([LM[i] for i in hold]); Ph = np.array([obs[i].uv for i in hold])
        hp.append(np.mean(reprojection_errors(res.pose, INTR, Wh, Ph)))
        hk.append(np.mean(reprojection_errors(kab.pose, INTR, Wh, Ph)))
    cp, ck, nees, hp, hk = map(np.array, (cp, ck, nees, hp, hk))
    NUM.update(dict(mc_trials=300, pnp_median_cm=float(np.median(cp) * 100), kabsch_median_cm=float(np.median(ck) * 100),
                    pnp_p95_cm=float(np.percentile(cp, 95) * 100), kabsch_p95_cm=float(np.percentile(ck, 95) * 100),
                    nees_mean=float(nees.mean()), nees_ci=float(1.96 * np.sqrt(12 / 300)),
                    holdout_pnp_median_px=float(np.median(hp)), holdout_kabsch_median_px=float(np.median(hk)),
                    center_std_example_cm=[float(x) for x in (calibrate_pnp(
                        np.array([LM[i] for i in sorted(simulate_observations(POSE, INTR, LM, rng=np.random.default_rng(0), pixel_sigma=sp))]),
                        np.array([o.uv for _, o in sorted(simulate_observations(POSE, INTR, LM, rng=np.random.default_rng(0), pixel_sigma=sp).items())]),
                        INTR, pixel_sigma=sp).center_std * 100)]))
    Z = np.linspace(1, 14, 200)
    sZ = Z ** 2 * sd / (f * B)
    sL = Z * sp / f
    NUM["range_example_Z12"] = dict(depth_sigma_m=float(12 ** 2 * sd / (f * B)), pixel_plane_sigma_m=float(12 * sp / f))

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
    ax = axs[0]
    ax.semilogy(Z, sZ, color=ORANGE, label=r"depth: $Z^2\sigma_d/(fB)$")
    ax.semilogy(Z, sL, color=TEAL, label=r"pixels: $Z\sigma_{px}/f$")
    ax.set_xlabel("range $Z$ (m)"); ax.set_ylabel("1-$\\sigma$ position error (m)")
    ax.set_title("(a) error vs. range", loc="left"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axs[1]
    for arr, c, lab in ((cp * 100, TEAL, "PnP (pixels)"), (ck * 100, ORANGE, "Kabsch (depth)")):
        s = np.sort(arr)
        ax.semilogx(s, np.arange(1, len(s) + 1) / len(s), color=c, label=lab)
    ax.set_xlabel("camera-center error (cm)"); ax.set_ylabel("fraction of trials")
    ax.set_xlim(0.01, 60); ax.set_title("(b) 300 simulated calibrations", loc="left"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axs[2]
    ax.hist(nees, bins=24, density=True, color=TEAL, alpha=0.6, edgecolor="white", lw=0.4, label="NEES")
    x = np.linspace(0.01, max(nees) * 1.05, 300)
    ax.plot(x, x ** 2 * np.exp(-x / 2) / 16, color="k", lw=1, label=r"$\chi^2_6$ density")
    ax.set_xlabel("NEES"); ax.set_ylabel("density")
    ax.set_title(f"(c) covariance consistency (mean {nees.mean():.2f})", loc="left"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "calibration_validation.pdf"), bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------- derived numbers
def physics_numbers():
    m, r, rho, cd = 0.0397, 0.0286, 1.2, 0.47   # 1.4 oz ball; Cd and rho are assumptions
    A = np.pi * r ** 2
    k = rho * cd * A / (2 * m)
    L = COURT.length
    NUM["drag"] = dict(mass_kg=m, radius_m=r, cd_assumed=cd, rho=rho, k_per_m=float(k), ballistic_length_m=float(1 / k),
                       speed_fraction_after_court=float(np.exp(-k * L)),
                       shortfall_m=float(L - np.log(1 + k * L) / k), shortfall_approx_m=float(0.5 * k * L ** 2),
                       drag_over_weight_at_80ms=float(0.5 * rho * cd * A * 80 ** 2 / (m * 9.81)))
    v = 180 * 0.44704
    NUM["speed_180mph_ms"] = float(v)
    NUM["m_per_frame"] = {"60fps": float(v / 60), "100fps": float(v / 100)}
    NUM["frames_per_court_length_60fps"] = float(L / (v / 60))
    NUM["drop_e_prior"] = [float(np.sqrt(0.68)), float(np.sqrt(0.72))]
    NUM["settle_time_ratio_e0.9"] = float((1 + 0.9) / (1 - 0.9))


if __name__ == "__main__":
    physics_numbers(); fig_court(); fig_pipeline(); fig_solver(); fig_calibration()
    with open(os.path.join(OUT, "numbers.json"), "w") as fh:
        json.dump(NUM, fh, indent=2)
    print(json.dumps(NUM, indent=2))
