"""
Dry-run the whole calibration pipeline on simulated court-visit data, before going to the court:
synthetic landmarks.csv + observations.csv are written, then calibrated exactly as real data will be.

    python scripts/synthetic_calibration_demo.py [--pixel-sigma 0.5] [--outdir demo_out]
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]  # works from any folder, with or without pip install -e .

from rwm.geometry.calibration import format_report, run_calibration, write_observations
from rwm.geometry.court import CourtGeometry
from rwm.geometry.projection import project_court_edges
from rwm.geometry.synthetic import (DEFAULT_INTRINSICS, back_wall_pose, nominal_landmarks,
                                    simulate_observations, write_landmarks_csv)

ap = argparse.ArgumentParser()
ap.add_argument("--pixel-sigma", type=float, default=0.5)
ap.add_argument("--outdir", default="demo_out")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)

court = CourtGeometry(6.096, 12.192, 6.096)
pose, intr = back_wall_pose(court), DEFAULT_INTRINSICS
lm = nominal_landmarks(court)
obs = simulate_observations(pose, intr, lm, pixel_sigma=a.pixel_sigma, rng=np.random.default_rng(a.seed))
holdout = {"N02", "T06", "T11", "N10"}
write_landmarks_csv(os.path.join(a.outdir, "landmarks.csv"), lm, holdout)
write_observations(os.path.join(a.outdir, "observations.csv"), obs)

res = run_calibration(os.path.join(a.outdir, "landmarks.csv"), os.path.join(a.outdir, "observations.csv"), intr)
print(f"true camera center: {np.round(pose.t_wc, 3)}   landmarks visible: {len(obs)} of {len(lm)} "
      f"(not visible from this pose: {sorted(set(lm) - set(obs))})\n")
print(format_report(res))
err = np.linalg.norm(res["pnp"].pose.t_wc - pose.t_wc)
print(f"\nPnP camera-center error vs truth: {err * 100:.2f} cm")
print(f"court-edge overlay segments available for drawing: {len(project_court_edges(court, res['pnp'].pose, intr))}")
