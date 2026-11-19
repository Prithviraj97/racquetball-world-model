"""Watch one closed-loop episode in the MuJoCo viewer (needs a display).

    python scripts/view_interception.py                        # real time, whole-court view
    python scripts/view_interception.py --slow 5 --view player # 5x slow motion, behind the racquet
    python scripts/view_interception.py --seed 3 --view zed    # another shot, seen from the ZED's pose
    python scripts/view_interception.py --perception oracle --no-drag

Views: overview (whole court), side, player, zed, free. In the window, [ and ] cycle the fixed cameras,
Esc switches to a free camera (left-drag rotates, right-drag pans, scroll zooms). Close to quit.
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
    ap.add_argument("--slow", type=float, default=1.0, help="slow-motion factor (1 = real time)")
    ap.add_argument("--view", choices=["overview", "side", "player", "zed", "free"], default="overview")
    ap.add_argument("--vmax", type=float, default=CFG["racquet"]["vmax_mps"])
    ap.add_argument("--amax", type=float, default=CFG["racquet"]["amax_mps2"])
    a = ap.parse_args()

    ep = Episode(np.random.default_rng(a.seed), a.perception, not a.no_drag, a.vmax, a.amax)
    sim = ep.sim
    dt = sim.model.opt.timestep
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        if a.view == "free":
            viewer.cam.lookat[:] = [sim.court.width / 2, sim.court.length / 2, 1.5]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 14.0, -90.0, -30.0
        else:
            name = "zed_left" if a.view == "zed" else a.view
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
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
