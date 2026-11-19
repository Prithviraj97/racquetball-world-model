"""Record one closed-loop episode to an animated GIF (and a still of the contact moment) from a MuJoCo camera.

    python scripts/record_interception.py --view overview --out sim_out/rally.gif
    python scripts/record_interception.py --view player --seed 3 --out sim_out/rally_player.gif

Views: overview, side, player, zed. Needs Pillow (pip install pillow).
"""

import argparse
import os
import sys

import mujoco
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from run_interception import CFG, Episode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--view", choices=["overview", "side", "player", "zed"], default="overview")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perception", choices=["oracle", "ekf"], default="ekf")
    ap.add_argument("--size", type=int, nargs=2, default=[960, 540], metavar=("W", "H"))
    ap.add_argument("--fps", type=float, default=50.0, help="GIF frames per second of simulated time")
    a = ap.parse_args()
    ep = Episode(np.random.default_rng(a.seed), a.perception, True, CFG["racquet"]["vmax_mps"],
                 CFG["racquet"]["amax_mps2"])
    sim = ep.sim
    r = mujoco.Renderer(sim.model, a.size[1], a.size[0])
    cam = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, "zed_left" if a.view == "zed" else a.view)
    every = max(1, int(round(1.0 / (a.fps * sim.model.opt.timestep))))
    frames, still, step = [], None, 0
    while sim.t < 2.0:
        ep.callback(sim)
        sim.step()
        step += 1
        hit = any(c.geom == "racquet" for c in sim.contacts)
        if step % every == 0 or (hit and still is None):
            r.update_scene(sim.data, camera=cam)
            img = Image.fromarray(r.render())
            if hit and still is None:
                still = img
                close = mujoco.MjvCamera()  # close-up of the racquet at the moment of contact
                close.lookat[:] = sim.data.xpos[mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "racquet")]
                close.distance, close.azimuth, close.elevation = 1.1, -60.0, -15.0
                r.update_scene(sim.data, camera=close)
                closeup = Image.fromarray(r.render())
            if step % every == 0:
                frames.append(img)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0)
    if still is not None:
        still.save(os.path.splitext(a.out)[0] + "_contact.png")
        closeup.save(os.path.splitext(a.out)[0] + "_racquet_closeup.png")
    print(ep.outcome())


if __name__ == "__main__":
    main()
