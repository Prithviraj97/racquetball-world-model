"""Write ball trajectories for the Blender renderer, using the court and ball in configs/court_physics.json.

    python scripts/make_sim_shots.py --out sim_out/shots.json                   # MuJoCo physics (default)
    python scripts/make_sim_shots.py --out sim_out/shots.json --engine rwm      # rwm closed-form solver

--engine mujoco (default) is the "real-world" path: soft contacts with the configured restitution and
contact time, plus air drag. --engine rwm is the idealized model (instantaneous impacts, no drag).
Each shot stores per-frame ground truth (position, velocity) and the contact events.
The renderer only replays positions; it never imports rwm.
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]  # works from any folder, with or without pip install -e .

from rwm.dynamics.collision import simulate  # noqa: E402
from rwm.dynamics.state import BallState  # noqa: E402
from sim import config  # noqa: E402

# name: (start position m, start velocity m/s). Moderate speeds (15-22 m/s) plus faster variants.
SHOTS = {
    "straight": ([3.0, 9.5, 1.0], [0.3, -18.0, 3.0]),
    "cross_court": ([1.5, 9.0, 0.8], [2.8, -16.0, 3.5]),
    "corner": ([3.5, 8.0, 1.2], [6.2, -18.0, 2.5]),
}
FAST = 1.6  # "_fast" variants: same start, velocity x1.6 (about 26-29 m/s)
SHOTS.update({k + "_fast": (p, [FAST * c for c in v]) for k, (p, v) in list(SHOTS.items())})


def rwm_shot(court, p0, v0, fps, duration, e, radius):
    traj = simulate(BallState(np.array(p0, float), np.array(v0, float), radius), court, duration, restitution=e)
    n = int(np.floor(traj.t_end * fps)) + 1
    states = [traj.state_at(k / fps) for k in range(n)]
    events = [{"t": ev.time, "plane": ev.plane, "p": ev.position.tolist()} for ev in traj.events]
    return states, events


def mujoco_shot(cfg, court, p0, v0, fps, duration):
    from sim.mujoco.court_env import CourtSim, center_at_contact
    bp = config.ball_params(cfg)
    s = CourtSim(court, bp, racquet=False, drag=True, timestep=cfg["mujoco"]["timestep_s"])
    s.reset(p0, v0)
    states, nxt = [], [0]

    def sample(sim):
        if sim.t >= nxt[0] / fps - 1e-12:
            states.append(sim.ball_state())
            nxt[0] += 1
    s.run(duration, sample)
    events = [{"t": c.t, "plane": c.geom, "p": center_at_contact(c, bp.radius).tolist()} for c in s.contacts]
    return states, events


def main():
    cfg = config.load()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", choices=["mujoco", "rwm"], default="mujoco")
    ap.add_argument("--duration", type=float, default=1.5)
    ap.add_argument("--after-first", type=int, default=None,
                    help="keep only this many frames after the first contact (saves render time)")
    a = ap.parse_args()
    court, fps = config.court(cfg), float(cfg["camera"]["fps"])
    radius, e = cfg["ball"]["radius_m"], cfg["ball"]["restitution"]
    shots = []
    for name, (p, v) in SHOTS.items():
        if a.engine == "rwm":
            states, events = rwm_shot(court, p, v, fps, a.duration, e, radius)
        else:
            states, events = mujoco_shot(cfg, court, p, v, fps, a.duration)
        if a.after_first is not None and events:
            states = states[:int(np.floor(events[0]["t"] * fps)) + 1 + a.after_first]
        frames = [{"frame": k, "t": k / fps, "p": np.asarray(pk).tolist(), "v": np.asarray(vk).tolist()}
                  for k, (pk, vk) in enumerate(states)]
        shots.append({"name": name, "fps": fps, "radius": radius, "restitution": e, "engine": a.engine,
                      "frames": frames, "events": events})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump({"court": cfg["court_m"], "engine": a.engine, "shots": shots}, fh)
    for s in shots:
        print(s["name"], len(s["frames"]), "frames;", ", ".join(f"{e['plane']}@{e['t']:.3f}s" for e in s["events"][:4]))


if __name__ == "__main__":
    main()
