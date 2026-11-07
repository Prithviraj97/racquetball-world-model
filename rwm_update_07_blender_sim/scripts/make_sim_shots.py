"""Write ball trajectories (from the closed-form solver) for the Blender renderer.

    python scripts/make_sim_shots.py --out sim_out/shots.json --fps 60

Each shot stores per-frame ground truth (position, velocity) and the exact contact
events. The renderer only replays positions; it never imports rwm.
"""

import argparse
import json

import numpy as np

from rwm.dynamics.collision import simulate
from rwm.dynamics.state import BallState
from rwm.geometry.court import CourtGeometry

COURT = CourtGeometry(6.096, 12.192, 6.096)

# name: (start position m, start velocity m/s). Speeds are moderate (15-22 m/s) for a first run.
SHOTS = {
    "straight": ([3.0, 9.5, 1.0], [0.3, -18.0, 3.0]),
    "cross_court": ([1.5, 9.0, 0.8], [2.8, -16.0, 3.5]),
    "corner": ([3.5, 8.0, 1.2], [6.2, -18.0, 2.5]),
}


def shot_record(name, p0, v0, fps, duration, e, radius):
    traj = simulate(BallState(np.array(p0, float), np.array(v0, float), radius), COURT, duration,
                    restitution=e)
    n = int(np.floor(traj.t_end * fps)) + 1
    frames = []
    for k in range(n):
        p, v = traj.state_at(k / fps)
        frames.append({"frame": k, "t": k / fps, "p": p.tolist(), "v": v.tolist()})
    events = [{"t": ev.time, "plane": ev.plane, "p": ev.position.tolist(),
               "v_before": ev.velocity_before.tolist(), "v_after": ev.velocity_after.tolist()}
              for ev in traj.events]
    return {"name": name, "fps": fps, "radius": radius, "restitution": e,
            "frames": frames, "events": events}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--duration", type=float, default=1.5)
    ap.add_argument("--restitution", type=float, default=0.83)  # prior from the ball rule
    ap.add_argument("--radius", type=float, default=0.0286)
    ap.add_argument("--court", type=float, nargs=3, default=None, metavar=("W", "L", "H"),
                    help="court size in m (use the size measured from the .blend); default regulation")
    a = ap.parse_args()
    global COURT
    if a.court:
        COURT = CourtGeometry(*a.court)
    shots = [shot_record(k, p, v, a.fps, a.duration, a.restitution, a.radius) for k, (p, v) in SHOTS.items()]
    with open(a.out, "w") as fh:
        json.dump({"court": [COURT.width, COURT.length, COURT.height], "shots": shots}, fh)
    for s in shots:
        print(s["name"], len(s["frames"]), "frames;", ", ".join(f"{e['plane']}@{e['t']:.3f}s" for e in s["events"][:4]))


if __name__ == "__main__":
    main()
