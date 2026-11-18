"""
Calibrate the fixed camera to the court frame from a court visit's data.

    python scripts/calibrate_camera.py --landmarks landmarks.csv --observations observations.csv \
        --fx 700 --fy 700 --cx 960 --cy 540 --out calibration.json

landmarks.csv     the filled docs/field/landmarks_template.csv (measured x_m,y_m,z_m; holdout flags)
observations.csv  id,u,v[,Xc,Yc,Zc]: each landmark's pixel in the calibration image (and optional
                  depth-derived camera-frame point). fx,fy,cx,cy come from the ZED calibration
                  for the SAME resolution the image was captured at.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]  # works from any folder, with or without pip install -e .

from rwm.geometry.calibration import format_report, run_calibration
from rwm.geometry.projection import CameraIntrinsics

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--landmarks", required=True)
ap.add_argument("--observations", required=True)
for k in ("fx", "fy", "cx", "cy"):
    ap.add_argument(f"--{k}", type=float, required=True)
ap.add_argument("--out", help="write the PnP pose to this JSON file")
a = ap.parse_args()

intr = CameraIntrinsics(a.fx, a.fy, a.cx, a.cy)
res = run_calibration(a.landmarks, a.observations, intr)
print(format_report(res))
if a.out:
    res["pnp"].pose.save(a.out, intr, {"method": "pnp", "fit_rms_px": res["pnp"].rms,
                                       "center_std_m": res["pnp"].center_std.tolist()})
    print(f"\nsaved {a.out}")
