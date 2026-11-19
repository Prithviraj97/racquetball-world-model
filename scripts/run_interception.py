"""Closed-loop simulation: opponent shot -> simulated ZED -> rwm EKF -> interception plan -> floating
racquet in MuJoCo -> return shot. Simulation only.

    python scripts/run_interception.py --episodes 60 --out sim_out/intercept

Conditions: perception = oracle (true state) or ekf (pixels + depth with ZED-style noise),
air drag in MuJoCo on/off. The racquet is an ideal floating body limited in speed and acceleration.
Writes one npz per episode, summary.csv and results.json.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]  # works from any folder, with or without pip install -e .
from sim import config  # noqa: E402
from sim.mujoco.court_env import CourtSim, camera_xml  # noqa: E402

from rwm.estimation.filter import CHI2_3_999, BallEKF, FilterConfig  # noqa: E402
from rwm.robotics.intercept import aim_velocity, hermite, hermite_limits, plan_hit, racquet_quat  # noqa: E402

CFG = config.load()                       # configs/court_physics.json
COURT = config.court(CFG)
FPS = float(CFG["camera"]["fps"])
INTR = config.intrinsics(CFG)
IMG = config.image_size(CFG)
BASELINE = config.baseline(CFG)
POSE = config.camera_pose(CFG)
SIGMA_PX, SIGMA_DISP = CFG["sensor_noise"]["pixel_px"], CFG["sensor_noise"]["disparity_px"]
E_BALL, E_RACQUET = CFG["ball"]["restitution"], CFG["racquet"]["restitution"]
TARGET = np.array([COURT.width / 2, 0.0, 0.6])
REST = np.array([COURT.width / 2, 9.5, 1.0])


def opponent_shot(rng):
    p0 = np.array([rng.uniform(1.0, 5.1), rng.uniform(8.0, 10.5), rng.uniform(0.5, 1.5)])
    tgt = np.array([rng.uniform(1.0, 5.1), 0.0, rng.uniform(0.8, 2.5)])
    return p0, aim_velocity(p0, tgt, rng.uniform(*CFG["opponent"]["shot_speed_mps"]))


class Episode:
    def __init__(self, rng, perception, drag, vmax, amax):
        self.rng, self.perception, self.vmax, self.amax = rng, perception, vmax, amax
        zed = camera_xml("zed_left", CFG["camera"]["position_m"], CFG["camera"]["target_m"],
                         float(np.degrees(2 * np.arctan(IMG[1] / 2 / INTR.fy))))
        self.sim = CourtSim(COURT, config.ball_params(CFG), racquet=True, drag=drag,
                            timestep=CFG["mujoco"]["timestep_s"], cameras=[zed])
        self.p0, self.v0 = opponent_shot(rng)
        self.sim.reset(self.p0, self.v0, REST, racquet_quat(np.array([0.0, -1.0, 0.0])))
        self.ekf = BallEKF(COURT, POSE, INTR, FilterConfig(
            radius=CFG["ball"]["radius_m"], restitution=E_BALL, sigma_accel=5.0, sigma_px=SIGMA_PX,
            sigma_disp=SIGMA_DISP, baseline=BASELINE))
        self.meas, self.log, self.plans = [], [], []
        self.seg = None      # (t0, p0, v0, t1, p1, v1, quat)
        self.plan = None
        self.committed = False
        self.next_frame = 0
        self.rejected = 0
        self.feasible_at_commit = None
        self.ball_at_hit = None   # true ball center at the committed contact time

    # ------------------------------------------------------------------ sensor + estimator
    def camera_frame(self, t):
        p, v = self.sim.ball_state()
        pc = POSE.to_camera(p[None])[0]
        rec = {"t": t, "p": p, "v": v, "uv": np.full(2, np.nan), "z": np.nan, "x": np.full(6, np.nan),
               "Pd": np.full(6, np.nan)}
        if pc[2] > 0.3:
            uv = INTR.project(pc[None])[0] + self.rng.normal(0, SIGMA_PX, 2)
            if 0 <= uv[0] < IMG[0] and 0 <= uv[1] < IMG[1]:
                z = pc[2] + self.rng.normal(0, pc[2] ** 2 * SIGMA_DISP / (INTR.fx * BASELINE))
                rec["uv"], rec["z"] = uv, z
        self.log.append(rec)
        if self.perception == "oracle":
            return np.concatenate([p, v])
        ok = [r for r in self.log if np.isfinite(r["z"])]
        if not np.isfinite(rec["z"]) or len(ok) < 2:
            if self.ekf.x is not None:
                self.ekf.predict(1 / FPS)
            return self.ekf.x
        if self.ekf.x is None:
            a, b = ok[-2], ok[-1]
            self.ekf.init(a["uv"], a["z"], b["uv"], b["z"], b["t"] - a["t"])
        else:
            self.ekf.predict(1 / FPS)
            nis = self.ekf.update(self.ekf.measurement(rec["uv"], rec["z"]),
                                  gate=CHI2_3_999 if self.rejected < 2 else None)
            self.rejected = self.rejected + 1 if nis > CHI2_3_999 and self.rejected < 2 else 0
        rec["x"], rec["Pd"] = self.ekf.x.copy(), np.diag(self.ekf.P).copy()
        return self.ekf.x

    # ------------------------------------------------------------------ racquet
    def racquet_now(self, t):
        if self.seg is None:
            return REST.copy(), np.zeros(3)
        t0, p0, v0, t1, p1, v1, _ = self.seg
        if t <= t1:
            return hermite(p0, v0, p1, v1, t1 - t0, t - t0)
        if t <= t1 + 0.03:  # short follow-through, then hold
            return p1 + v1 * (t - t1), v1
        return p1 + v1 * 0.03, np.zeros(3)

    def replan(self, t, state):
        if self.committed or state is None or len([r for r in self.log if np.isfinite(r["z"])]) < 6:
            return
        plan = plan_hit(t, (state[:3], state[3:]), COURT, radius=CFG["ball"]["radius_m"], restitution=E_BALL,
                        target=TARGET, e_r=E_RACQUET)
        if plan is None:
            return
        p_r, v_r = self.racquet_now(t)
        T = plan.t_hit - t
        if T <= 0:
            return
        vpk, apk = hermite_limits(p_r, v_r, plan.racquet_pos, plan.speed * plan.normal, T)
        feasible = bool(vpk <= self.vmax and apk <= self.amax)
        self.plans.append([t, plan.t_hit, *plan.ball_pos, *plan.racquet_pos, plan.speed, float(feasible)])
        if feasible:  # the racquet never exceeds its limits: infeasible plans are not executed
            self.plan = plan
            self.seg = (t, p_r, v_r, plan.t_hit, plan.racquet_pos, plan.speed * plan.normal, racquet_quat(plan.normal))
        if plan.t_hit - t < 0.06:
            self.committed, self.feasible_at_commit = True, feasible

    def callback(self, sim):
        t = sim.t
        if t >= self.next_frame / FPS - 1e-9:
            state = self.camera_frame(t)
            self.replan(t, state)
            self.next_frame += 1
        if self.committed and self.plan is not None and self.ball_at_hit is None and t >= self.plan.t_hit:
            self.ball_at_hit = sim.ball_state()[0]
        p, v = self.racquet_now(t)
        quat = self.seg[6] if self.seg is not None else racquet_quat(np.array([0.0, -1.0, 0.0]))
        sim.set_racquet(p, quat, v)

    def run(self, duration=2.5):
        self.sim.run(duration, self.callback)
        return self.outcome()

    def outcome(self):
        cs = self.sim.contacts
        hit = next((c for c in cs if c.geom == "racquet"), None)
        out = {"hit": hit is not None, "frame_hit": hit is not None and "rim" in hit.part, "legal_return": False, "front_wall_err_cm": np.nan,
               "contact_pred_err_cm": np.nan, "had_plan": self.plan is not None,
               "feasible_at_commit": self.feasible_at_commit}
        if self.ball_at_hit is not None:  # predicted vs true ball center at the committed contact time
            out["contact_pred_err_cm"] = 100 * float(np.linalg.norm(self.ball_at_hit - self.plan.ball_pos))
        if hit is not None:
            after = [c for c in cs if c.t > hit.t and c.geom != "racquet"]
            if after and after[0].geom == "front_wall":
                out["legal_return"] = True
                fw = after[0].pos
                out["front_wall_err_cm"] = 100 * float(np.hypot(fw[0] - TARGET[0], fw[2] - TARGET[2]))
        return out

    def save(self, path, outcome):
        L = self.log
        np.savez_compressed(path, t=np.array([r["t"] for r in L]), p_true=np.array([r["p"] for r in L]),
                            v_true=np.array([r["v"] for r in L]), uv=np.array([r["uv"] for r in L]),
                            z=np.array([r["z"] for r in L]), x_est=np.array([r["x"] for r in L]),
                            P_diag=np.array([r["Pd"] for r in L]), plans=np.array(self.plans),
                            contacts=np.array([[c.t, *c.pos] for c in self.sim.contacts]),
                            contact_geoms=np.array([c.geom for c in self.sim.contacts]),
                            shot=np.concatenate([self.p0, self.v0]), outcome=json.dumps(outcome))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--vmax", type=float, default=CFG["racquet"]["vmax_mps"], help="racquet speed limit (m/s)")
    ap.add_argument("--amax", type=float, default=CFG["racquet"]["amax_mps2"], help="racquet accel limit (m/s^2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conditions", nargs="*", default=["oracle_nodrag", "oracle_drag", "ekf_nodrag", "ekf_drag"])
    ap.add_argument("--shot-speed", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                    help="opponent shot speed range in m/s (default: from the config)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, results = [], {"label": "SIMULATION ONLY (MuJoCo ball + floating racquet)", "vmax": a.vmax,
                         "amax": a.amax, "conditions": {}}
    if a.shot_speed:
        CFG["opponent"]["shot_speed_mps"] = list(a.shot_speed)
    results["shot_speed_mps"] = CFG["opponent"]["shot_speed_mps"]
    for name in a.conditions:
        perception, drag = name.split("_")[0], name.endswith("_drag")
        if True:
            rng = np.random.default_rng(a.seed)  # same shots in every condition
            outs = []
            for i in range(a.episodes):
                ep = Episode(rng, perception, drag, a.vmax, a.amax)
                o = ep.run()
                os.makedirs(os.path.join(a.out, name), exist_ok=True)
                ep.save(os.path.join(a.out, name, f"ep{i:03d}.npz"), o)
                outs.append(o)
                rows.append({"condition": name, "episode": i, **o})
            planned = [o for o in outs if o["had_plan"]]
            res = {"episodes": len(outs), "planned": len(planned),
                   "hit_rate": float(np.mean([o["hit"] for o in outs])),
                   "frame_hit_rate": float(np.mean([o["frame_hit"] for o in outs])),
                   "legal_return_rate": float(np.mean([o["legal_return"] for o in outs])),
                   "contact_pred_err_cm_median": float(np.nanmedian([o["contact_pred_err_cm"] for o in planned])),
                   "front_wall_err_cm_median": float(np.nanmedian([o["front_wall_err_cm"] for o in outs]))
                   if any(o["legal_return"] for o in outs) else None}
            results["conditions"][name] = res
            print(name, res, flush=True)
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
