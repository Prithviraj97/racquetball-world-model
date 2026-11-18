"""Independent-engine check (layer L4): MuJoCo soft-contact ball vs the rwm closed-form solver.

    python scripts/mujoco_bounce_check.py

Drag and friction are off in MuJoCo here so both sides model the same physics; differences then
come from MuJoCo's finite (about 3 ms) contacts. Prints the restitution measured in a 100-inch drop
and the per-contact time/position differences for the three test shots.
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]  # works from any folder, with or without pip install -e .

from rwm.dynamics.collision import simulate  # noqa: E402
from rwm.dynamics.state import BallState  # noqa: E402
from sim import config  # noqa: E402
from sim.mujoco.court_env import CourtSim, center_at_contact  # noqa: E402

CFG = config.load()
COURT = config.court(CFG)
E = CFG["ball"]["restitution"]
SHOTS = {"straight": ([3.0, 9.5, 1.0], [0.3, -18.0, 3.0]),
         "cross_court": ([1.5, 9.0, 0.8], [2.8, -16.0, 3.5]),
         "corner": ([3.5, 8.0, 1.2], [6.2, -18.0, 2.5])}


def main():
    bp = config.ball_params(CFG)
    s = CourtSim(COURT, bp, racquet=False, drag=False, timestep=CFG["mujoco"]["timestep_s"])
    s.reset([3.0, 6.0, 2.54 + bp.radius], [0, 0, 0])
    s.run(1.0)
    c = s.contacts[0]
    print(f"100 in drop: impact {c.v_before[2]:.3f} m/s, restitution {-c.v_after[2] / c.v_before[2]:.4f} "
          f"(target {E})")
    for name, (p, v) in SHOTS.items():
        tr = simulate(BallState(np.array(p), np.array(v), bp.radius), COURT, 1.5, restitution=E)
        s.reset(p, v)
        s.run(1.5)
        mj = s.contacts
        print(f"\n{name}:  plane            rwm t (s)   MuJoCo t (s)   dt (ms)   |dp| (cm)")
        for ev, c in zip(tr.events, mj):
            ok = "" if c.geom == ev.plane else f"   <- MuJoCo: {c.geom}"
            p_mj = center_at_contact(c, bp.radius)
            print(f"   {ev.plane:<14} {ev.time:10.4f} {c.t:13.4f} {1e3 * (c.t - ev.time):9.2f} "
                  f"{100 * np.linalg.norm(p_mj - ev.position):10.2f}{ok}")


if __name__ == "__main__":
    main()
