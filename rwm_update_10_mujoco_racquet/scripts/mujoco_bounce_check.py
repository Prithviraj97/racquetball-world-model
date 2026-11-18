"""Independent-engine check (layer L4): MuJoCo soft-contact ball vs the rwm closed-form solver.

    python scripts/mujoco_bounce_check.py

Drag and friction are off in MuJoCo here so both sides model the same physics; differences then
come from MuJoCo's finite (about 3 ms) contacts. Prints the restitution measured in a 100-inch drop
and the per-contact time/position differences for the three test shots.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sim", "mujoco"))
from court_env import BallParams, CourtSim  # noqa: E402

from rwm.dynamics.collision import simulate  # noqa: E402
from rwm.dynamics.state import BallState  # noqa: E402
from rwm.geometry.court import CourtGeometry  # noqa: E402

COURT = CourtGeometry(6.10, 12.19, 6.10)
SHOTS = {"straight": ([3.0, 9.5, 1.0], [0.3, -18.0, 3.0]),
         "cross_court": ([1.5, 9.0, 0.8], [2.8, -16.0, 3.5]),
         "corner": ([3.5, 8.0, 1.2], [6.2, -18.0, 2.5])}


def main():
    bp = BallParams()
    s = CourtSim(COURT, bp, racquet=False, drag=False)
    s.reset([3.0, 6.0, 2.54 + bp.radius], [0, 0, 0])
    s.run(1.0)
    c = s.contacts[0]
    print(f"100 in drop: impact {c.v_before[2]:.3f} m/s, restitution {-c.v_after[2] / c.v_before[2]:.4f} "
          f"(target 0.83)")
    for name, (p, v) in SHOTS.items():
        tr = simulate(BallState(np.array(p), np.array(v), bp.radius), COURT, 1.5, restitution=0.83)
        s.reset(p, v)
        s.run(1.5)
        mj = s.contacts
        print(f"\n{name}:  plane            rwm t (s)   MuJoCo t (s)   dt (ms)   |dp| (cm)")
        for ev, c in zip(tr.events, mj):
            ok = "" if c.geom == ev.plane else f"   <- MuJoCo: {c.geom}"
            p_mj = s_ball_center(c, bp.radius, ev.plane)
            print(f"   {ev.plane:<14} {ev.time:10.4f} {c.t:13.4f} {1e3 * (c.t - ev.time):9.2f} "
                  f"{100 * np.linalg.norm(p_mj - ev.position):10.2f}{ok}")


def s_ball_center(c, r, plane):
    """Ball center at contact onset from MuJoCo's contact point (offset r along the inward normal)."""
    n = {"floor": (0, 0, 1), "ceiling": (0, 0, -1), "front_wall": (0, 1, 0), "back_wall": (0, -1, 0),
         "left_wall": (1, 0, 0), "right_wall": (-1, 0, 0)}[plane]
    return c.pos + r * np.array(n, float)


if __name__ == "__main__":
    main()
