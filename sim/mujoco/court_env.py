"""MuJoCo racquetball court: independent physics for the ball and a floating racquet.

The court box comes from rwm's CourtGeometry, so MuJoCo, Blender and rwm share one geometry.
MuJoCo's soft contact is a different impact model from rwm's instantaneous restitution law,
which is what makes it a useful independent check. Air drag is applied as an explicit force
F = -k m |v| v (k from an assumed Cd), so it can be switched off for the solver cross-check.

The racquet is kinematic: its pose and velocity are set every step (an ideal, speed- and
acceleration-limited "robot"). MuJoCo uses that velocity in the ball-racquet contact.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import mujoco
import numpy as np

RHO_AIR = 1.2


@dataclass
class BallParams:
    radius: float = 0.0286
    mass: float = 0.0397
    cd: float = 0.47                # assumed (smooth sphere); fit from real flights later
    # MuJoCo direct-mode solref (-stiffness, -damping), mass-normalized: a spring-damper contact with
    # restitution e = exp(-zeta*pi/sqrt(1-zeta^2)), zeta = b/(2 sqrt(k)), duration ~ pi/sqrt(k).
    # k = 1.1e6 gives ~3 ms contacts; b is tuned by scripts/mujoco_bounce_check.py for e = 0.83.
    solref_wall: tuple = (-1.1e6, -124.0)
    solref_racquet: tuple = (-1.1e6, -124.0)
    friction: float = 0.0           # frictionless to match the rwm baseline unless changed

    @property
    def k_drag(self):
        return RHO_AIR * self.cd * np.pi * self.radius ** 2 / (2 * self.mass)


def court_xml(court, ball: BallParams, racquet: bool = True, timestep: float = 2e-4) -> str:
    W, L, H = court.width, court.length, court.height
    t = 0.1
    sw = " ".join(str(v) for v in ball.solref_wall)
    sr = " ".join(str(v) for v in ball.solref_racquet)
    walls = {  # name: (center, half-size); inner faces lie exactly on the court planes
        "floor": ((W / 2, L / 2, -t), (W / 2 + t, L / 2 + t, t)),
        "ceiling": ((W / 2, L / 2, H + t), (W / 2 + t, L / 2 + t, t)),
        "front_wall": ((W / 2, -t, H / 2), (W / 2 + t, t, H / 2 + t)),
        "back_wall": ((W / 2, L + t, H / 2), (W / 2 + t, t, H / 2 + t)),
        "left_wall": ((-t, L / 2, H / 2), (t, L / 2 + t, H / 2 + t)),
        "right_wall": ((W + t, L / 2, H / 2), (t, L / 2 + t, H / 2 + t)),
    }
    geoms = "\n".join(
        f'    <geom name="{n}" type="box" pos="{c[0]} {c[1]} {c[2]}" size="{s[0]} {s[1]} {s[2]}" '
        f'solref="{sw}" friction="{ball.friction} 0 0" rgba="{".75 .6 .4 1" if n == "floor" else ".9 .9 .9 .12"}"/>'
        for n, (c, s) in walls.items())
    rq = ""
    if racquet:  # strung head ~ 0.25 m wide; thin cylinder whose axis is the face normal
        rq = f'''
    <body name="racquet" pos="0 0 0">  <!-- slide joints carry the full position -->
      <joint name="rq_x" type="slide" axis="1 0 0"/><joint name="rq_y" type="slide" axis="0 1 0"/>
      <joint name="rq_z" type="slide" axis="0 0 1"/>
      <joint name="rq_ball" type="ball"/>
      <geom name="racquet" type="cylinder" size="0.125 0.01" mass="0.2" solref="{sr}"
            friction="{ball.friction} 0 0" rgba=".85 .1 .1 1"/>
    </body>'''
    return f'''<mujoco model="racquetball_court">
  <option timestep="{timestep}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual><headlight ambient=".5 .5 .5" diffuse=".5 .5 .5"/></visual>
  <default><geom condim="{1 if ball.friction == 0 else 3}" solimp="0.99 0.999 0.0001"/></default>
  <worldbody>
{geoms}
    <body name="ball" pos="{W / 2} {L / 2} 1">
      <freejoint name="ball"/>
      <geom name="ball" type="sphere" size="{ball.radius}" mass="{ball.mass}" rgba=".05 .3 .95 1"/>
      <geom name="ball_halo" type="sphere" size="0.08" mass="0" contype="0" conaffinity="0"
            rgba=".05 .3 .95 .3"/>  <!-- viewer aid only: no mass, no contacts -->
    </body>{rq}
  </worldbody>{'<contact><exclude body1="racquet" body2="world"/></contact>' if racquet else ''}
</mujoco>'''


@dataclass
class Contact:
    t: float
    geom: str
    pos: np.ndarray
    v_before: np.ndarray
    v_after: Optional[np.ndarray] = None


class CourtSim:
    def __init__(self, court, ball: BallParams = BallParams(), racquet: bool = True,
                 drag: bool = True, timestep: float = 2e-4):
        self.court, self.ball, self.drag = court, ball, drag
        self.model = mujoco.MjModel.from_xml_string(court_xml(court, ball, racquet, timestep))
        self.data = mujoco.MjData(self.model)
        self.has_racquet = racquet
        self.ball_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
        self.ball_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.contacts: List[Contact] = []
        self._in_contact = {}

    # -------------------------------------------------------------- ball
    def reset(self, p, v, racquet_pos=None, racquet_quat=(1, 0, 0, 0)):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3], self.data.qpos[3:7] = p, (1, 0, 0, 0)
        self.data.qvel[:3] = v
        if self.has_racquet:
            self.set_racquet(racquet_pos if racquet_pos is not None else
                             [self.court.width / 2, self.court.length - 1.5, 1.0], racquet_quat, np.zeros(3))
        self.contacts, self._in_contact = [], {}
        mujoco.mj_forward(self.model, self.data)

    @property
    def t(self):
        return self.data.time

    def ball_state(self):
        return self.data.qpos[:3].copy(), self.data.qvel[:3].copy()

    # -------------------------------------------------------------- racquet (kinematic)
    def set_racquet(self, pos, quat, vel, omega=np.zeros(3)):
        """quat (w, x, y, z): rotates the cylinder axis (local z) to the face normal."""
        q, dq = self.data.qpos, self.data.qvel
        q[7:10], q[10:14] = pos, quat
        dq[6:9], dq[9:12] = vel, omega

    # -------------------------------------------------------------- stepping
    def step(self):
        d = self.data
        if self.drag:
            v = d.qvel[:3]
            d.xfrc_applied[self.ball_body, :3] = -self.ball.k_drag * self.ball.mass * np.linalg.norm(v) * v
        rq = (d.qpos[7:14].copy(), d.qvel[6:12].copy()) if self.has_racquet else None
        v_before = d.qvel[:3].copy()
        mujoco.mj_step(self.model, d)
        if rq is not None:  # keep the racquet on its commanded path (it is not pushed by the ball)
            d.qpos[7:14], d.qvel[6:12] = rq[0], rq[1]
            d.qpos[7:10] += rq[1][:3] * self.model.opt.timestep
        self._log_contacts(v_before)

    def _log_contacts(self, v_before):
        d = self.data
        touching = {}
        for i in range(d.ncon):
            c = d.contact[i]
            if self.ball_geom in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self.ball_geom else c.geom1
                touching[mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other)] = c.pos.copy()
        for name, pos in touching.items():
            if name not in self._in_contact:
                self.contacts.append(Contact(d.time, name, pos, v_before))
                self._in_contact[name] = self.contacts[-1]
        for name in list(self._in_contact):
            if name not in touching:
                self._in_contact.pop(name).v_after = d.qvel[:3].copy()

    def run(self, duration, callback=None):
        n = int(round(duration / self.model.opt.timestep))
        for _ in range(n):
            if callback is not None:
                callback(self)
            self.step()


INWARD_NORMAL = {"floor": (0, 0, 1), "ceiling": (0, 0, -1), "front_wall": (0, 1, 0), "back_wall": (0, -1, 0),
                 "left_wall": (1, 0, 0), "right_wall": (-1, 0, 0)}


def center_at_contact(c: Contact, radius: float) -> np.ndarray:
    """Ball center at contact onset, from MuJoCo's contact point on a court surface."""
    return c.pos + radius * np.array(INWARD_NORMAL[c.geom], float)
