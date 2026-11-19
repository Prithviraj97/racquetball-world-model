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


# Racquet dimensions (USA Racquetball rule 2: total length at most 22 in = 0.559 m). Head is an oval
# string bed 28 x 23 cm; local frame: z = face normal, y = from handle toward the tip, origin = head center.
HEAD_HALF = (0.115, 0.14)       # half width (x), half length (y) of the string bed
BED_HALF_THICK = 0.004


def racquet_xml(solref, friction) -> str:
    a, b = HEAD_HALF
    n = 28
    pts = [(1.03 * a * np.cos(2 * np.pi * k / n), 1.03 * b * np.sin(2 * np.pi * k / n)) for k in range(n)]
    rim = "\n".join(  # frame: ring of capsules around the string bed (collides)
        f'      <geom name="racquet_rim{k}" type="capsule" fromto="{p[0]:.4f} {p[1]:.4f} 0 {q[0]:.4f} {q[1]:.4f} 0" '
        f'size="0.0075" mass="0" solref="{solref}" friction="{friction} 0 0" rgba=".15 .15 .18 1"/>'
        for k, (p, q) in enumerate(zip(pts, pts[1:] + pts[:1])))
    strings = []
    for x in np.arange(-a + 0.012, a - 0.005, 0.017):  # mains (along y), visual only
        h = b * np.sqrt(max(1 - (x / a) ** 2, 0))
        strings.append(f'      <geom type="capsule" fromto="{x:.4f} {-h:.4f} 0 {x:.4f} {h:.4f} 0" size="0.0007" '
                       f'mass="0" contype="0" conaffinity="0" rgba=".95 .95 .85 1"/>')
    for y in np.arange(-b + 0.012, b - 0.005, 0.017):  # crosses (along x), visual only
        w = a * np.sqrt(max(1 - (y / b) ** 2, 0))
        strings.append(f'      <geom type="capsule" fromto="{-w:.4f} {y:.4f} 0 {w:.4f} {y:.4f} 0" size="0.0007" '
                       f'mass="0" contype="0" conaffinity="0" rgba=".95 .95 .85 1"/>')
    strings = "\n".join(strings)
    yb = -1.03 * b
    return f'''
    <body name="racquet" pos="0 0 0">  <!-- slide joints carry the full position -->
      <joint name="rq_x" type="slide" axis="1 0 0"/><joint name="rq_y" type="slide" axis="0 1 0"/>
      <joint name="rq_z" type="slide" axis="0 0 1"/>
      <joint name="rq_ball" type="ball"/>
      <geom name="racquet_bed" type="ellipsoid" size="{a} {b} {BED_HALF_THICK}" mass="0.2" solref="{solref}"
            friction="{friction} 0 0" rgba=".9 .9 .8 .25"/>
{rim}
{strings}
      <geom name="racquet_throat_l" type="capsule" fromto="-0.04 {yb + 0.01:.4f} 0 0 {yb - 0.06:.4f} 0" size="0.007"
            mass="0" contype="0" conaffinity="0" rgba=".15 .15 .18 1"/>
      <geom name="racquet_throat_r" type="capsule" fromto="0.04 {yb + 0.01:.4f} 0 0 {yb - 0.06:.4f} 0" size="0.007"
            mass="0" contype="0" conaffinity="0" rgba=".15 .15 .18 1"/>
      <geom name="racquet_handle" type="capsule" fromto="0 {yb - 0.06:.4f} 0 0 {yb - 0.26:.4f} 0" size="0.014"
            mass="0" contype="0" conaffinity="0" rgba=".05 .05 .05 1"/>
    </body>'''


def court_lines_xml(W, L) -> str:
    """Floor markings (visual only): service line 15 ft, short line 20 ft, service-box lines 18 in from the
    side walls, drive-serve lines 3 ft, dashed receiving line 25 ft. Lines are 1.5 in wide."""
    lw, z = 0.0381, 0.0008
    def box(x0, x1, y0, y1, rgba):
        return (f'    <geom type="box" pos="{(x0 + x1) / 2:.4f} {(y0 + y1) / 2:.4f} {z}" '
                f'size="{(x1 - x0) / 2:.4f} {(y1 - y0) / 2:.4f} {z}" contype="0" conaffinity="0" rgba="{rgba}"/>')
    red, out = ".8 .1 .1 1", []
    out += [box(0, W, 4.572, 4.572 + lw, red), box(0, W, 6.096 - lw, 6.096, red)]
    for x in (0.457, W - 0.457 - lw, 0.914, W - 0.914 - lw):
        out.append(box(x, x + lw, 4.572, 6.096, red))
    for k in range(12):
        x0 = k * W / 12 + 0.06
        out.append(box(x0, x0 + W / 24, 7.620, 7.620 + lw, red))
    return "\n".join(out)


def camera_xml(name, pos, target, fovy, up=(0.0, 0.0, 1.0)) -> str:
    """Fixed MuJoCo camera looking from pos at target (image x right, image y up)."""
    pos, target, up = (np.asarray(v, float) for v in (pos, target, up))
    fwd = (target - pos) / np.linalg.norm(target - pos)
    x = np.cross(fwd, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, fwd)
    return (f'    <camera name="{name}" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" fovy="{fovy:.1f}" '
            f'xyaxes="{x[0]:.4f} {x[1]:.4f} {x[2]:.4f} {y[0]:.4f} {y[1]:.4f} {y[2]:.4f}"/>')


def court_xml(court, ball: BallParams, racquet: bool = True, timestep: float = 2e-4, cameras=()) -> str:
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
    rq = racquet_xml(sr, ball.friction) if racquet else ""
    cams = "\n".join([camera_xml("overview", (W / 2, L + 2.5, 6.5), (W / 2, L * 0.42, 0.3), 70),
                      camera_xml("side", (W + 7.0, L * 0.55, 4.5), (W / 2, L * 0.5, 1.5), 60),
                      camera_xml("player", (W / 2, L - 0.4, 1.9), (W / 2, 0.0, 1.2), 75)] + list(cameras))
    return f'''<mujoco model="racquetball_court">
  <option timestep="{timestep}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual><headlight ambient=".5 .5 .5" diffuse=".5 .5 .5"/><global fovy="60" offwidth="1920" offheight="1080"/></visual>
  <default><geom condim="{1 if ball.friction == 0 else 3}" solimp="0.99 0.999 0.0001"/></default>
  <worldbody>
{geoms}
{court_lines_xml(W, L)}
    <light pos="{W / 2} {L * 0.25} {H - 0.05}" dir="0 0 -1" diffuse=".45 .45 .45" castshadow="false"/>
    <light pos="{W / 2} {L * 0.75} {H - 0.05}" dir="0 0 -1" diffuse=".45 .45 .45" castshadow="false"/>
{cams}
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
    part: str = ""          # for racquet contacts: "racquet_bed" (strings) or "racquet_rimK" (frame)


class CourtSim:
    def __init__(self, court, ball: BallParams = BallParams(), racquet: bool = True,
                 drag: bool = True, timestep: float = 2e-4, cameras=()):
        self.court, self.ball, self.drag = court, ball, drag
        self.model = mujoco.MjModel.from_xml_string(court_xml(court, ball, racquet, timestep, cameras))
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
        """quat (w, x, y, z) of the racquet frame: local z = face normal, local y = handle -> tip."""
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
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other)
                key = "racquet" if name.startswith("racquet") else name
                touching.setdefault(key, (c.pos.copy(), name))
        for name, (pos, part) in touching.items():
            if name not in self._in_contact:
                self.contacts.append(Contact(d.time, name, pos, v_before, part=part))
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
