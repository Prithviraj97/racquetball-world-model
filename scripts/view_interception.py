"""Watch one closed-loop episode in the MuJoCo viewer (needs a display).

    python scripts/view_interception.py                      # EKF perception, drag on, shot seed 0
    python scripts/view_interception.py --seed 3 --slow 10   # another shot, 10x slower than real time
    python scripts/view_interception.py --perception oracle --no-drag

Mouse: left-drag rotates, right-drag pans, scroll zooms. Close the window to quit; rerun to replay.
On macOS run it with `mjpython` instead of `python`.
"""

import argparse
import os
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]  # works from any folder, with or without pip install -e .
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from run_interception import CFG, Episode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perception", choices=["oracle", "ekf"], default="ekf")
    ap.add_argument("--no-drag", action="store_true")
    ap.add_argument("--slow", type=float, default=5.0, help="slow-motion factor (1 = real time)")
    ap.add_argument("--vmax", type=float, default=CFG["racquet"]["vmax_mps"])
    ap.add_argument("--amax", type=float, default=CFG["racquet"]["amax_mps2"])
    a = ap.parse_args()

    ep = Episode(np.random.default_rng(a.seed), a.perception, not a.no_drag, a.vmax, a.amax)
    sim = ep.sim
    dt = sim.model.opt.timestep
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        viewer.cam.lookat[:] = [sim.court.width / 2, 7.0, 1.2]  # behind the racquet, facing the front wall
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 8.5, -90.0, -18.0
        while viewer.is_running():
            ep.callback(sim)
            sim.step()
            if int(round(sim.t / dt)) % 40 == 0:  # redraw every 8 ms of sim time
                viewer.sync()
                time.sleep(40 * dt * a.slow)
            if sim.t > 2.5:  # episode over: print the outcome and keep the last frame on screen
                print(ep.outcome(), flush=True)
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(0.05)

if __name__ == "__main__":
    main()
