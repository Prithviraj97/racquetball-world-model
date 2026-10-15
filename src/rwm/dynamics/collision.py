"""
Closed-form collision solver -- the runtime method.

Event-driven: between contacts the ball follows an exact parabola, so we
solve for the next contact time analytically, jump straight to it, apply
the restitution response, and repeat. There is no timestep integration,
hence no integration drift across multi-bounce sequences.

Model (current scope): point-mass ball, frictionless walls, constant
gravity, per-surface restitution. Drag, spin and friction are not modeled
yet. Collisions are resolved against the court shrunk by the ball radius
(see CourtGeometry.inset_planes), so a contact is the ball *center*
reaching a face of that inset box.

Multi-plane contact (edges and corners): planes whose hit times coincide
(within `tie_tol`) form one contact set S, and the response is

    v+ = v- - sum_{i in S} (1 + e_i) (v- . n_i) n_i

Because the court's normals are mutually orthogonal, the impulses do not
interact in this model, so this equals resolving the planes one after
another in any order. Friction/spin would break that decoupling -- that is
where a complementarity (LCP) formulation becomes necessary.

Independence rule: this module must not import or reuse anything from
rwm.dynamics.reference_sim. It is checked against that module in
tests/test_collision.py.
"""

from dataclasses import dataclass
from typing import Dict, List, Union

import numpy as np

from rwm.dynamics.state import BallState, CollisionEvent

Restitution = Union[float, Dict[str, float]]


@dataclass
class Segment:
    """One exact free-flight arc: state at t0, valid until t1."""
    t0: float
    p0: np.ndarray
    v0: np.ndarray
    t1: float


@dataclass
class Trajectory:
    segments: List[Segment]
    events: List[CollisionEvent]
    gravity: float
    t_end: float
    settled: bool = False  # True if the run stopped because the ball came to rest

    def state_at(self, t: float):
        """Exact (position, velocity) at time t, from the closed-form arcs."""
        if t < self.segments[0].t0 - 1e-12 or t > self.t_end + 1e-12:
            raise ValueError(f"t={t} outside [{self.segments[0].t0}, {self.t_end}]")
        seg = self.segments[-1]
        for s in self.segments:
            if t <= s.t1:
                seg = s
                break
        tau = t - seg.t0
        g_vec = np.array([0.0, 0.0, -self.gravity])
        return seg.p0 + seg.v0 * tau + 0.5 * g_vec * tau ** 2, seg.v0 + g_vec * tau

    def positions_at(self, times) -> np.ndarray:
        return np.array([self.state_at(t)[0] for t in times])


def _time_to_planes(p, v, planes, g):
    """Earliest time each inset plane is reached, for planes the ball can reach."""
    times = {}
    for name, (axis, bound, direction) in planes.items():
        if axis < 2:
            vk = v[axis]
            if direction * vk > 0.0:  # moving toward this face
                times[name] = max((bound - p[axis]) / vk, 0.0)
        elif name == "floor":
            gap = max(p[2] - bound, 0.0)
            disc = v[2] ** 2 + 2.0 * g * gap
            times[name] = max((v[2] + np.sqrt(disc)) / g, 0.0)
        else:  # ceiling: smaller root = first crossing, before the arc comes back down
            gap = max(bound - p[2], 0.0)
            disc = v[2] ** 2 - 2.0 * g * gap
            if v[2] > 0.0 and disc >= 0.0:
                times[name] = max((v[2] - np.sqrt(disc)) / g, 0.0)
    return times


def simulate(initial: BallState, court, duration: float, *,
             gravity: float = 9.81, restitution: Restitution = 0.95,
             tie_tol: float = 1e-9, rest_speed: float = 1e-3,
             max_events: int = 10_000) -> Trajectory:
    """Closed-form, event-driven simulation of one ball inside the court.

    restitution: a float for all surfaces, or a dict {plane_name: e}.
    rest_speed: if the rebound speed off the floor falls below this, the ball
        is treated as settled and the run stops (avoids the infinite
        Zeno sequence of ever-smaller bounces).
    """
    if gravity <= 0.0:
        raise ValueError("gravity must be positive")
    r = initial.radius
    if not court.contains_center(initial.position, r):
        raise ValueError("initial ball is not inside the court (center must be within the inset box)")

    planes = court.inset_planes(r)
    normals = court.normals()
    g_vec = np.array([0.0, 0.0, -gravity])

    def e_of(name):
        return restitution[name] if isinstance(restitution, dict) else restitution

    t = 0.0
    p = initial.position.astype(float).copy()
    v = initial.velocity.astype(float).copy()
    segments: List[Segment] = []
    events: List[CollisionEvent] = []
    settled = False

    while t < duration and len(events) < max_events:
        times = _time_to_planes(p, v, planes, gravity)
        tau = min(times.values())

        if t + tau >= duration:
            segments.append(Segment(t, p.copy(), v.copy(), duration))
            t = duration
            break

        p_hit = p + v * tau + 0.5 * g_vec * tau ** 2
        v_hit = v + g_vec * tau
        contact = [n for n, tk in times.items() if tk - tau <= tie_tol]
        for name in contact:  # snap to the plane exactly; removes rounding drift
            axis, bound, _ = planes[name]
            p_hit[axis] = bound

        approaching = [n for n in contact if np.dot(v_hit, normals[n]) < 0.0]
        segments.append(Segment(t, p.copy(), v.copy(), t + tau))
        t += tau
        if not approaching:  # resting contact (e.g. at rest on the floor)
            settled = True
            break

        v_after = v_hit.copy()
        for name in approaching:  # all responses use the pre-impact velocity
            n = normals[name]
            v_after -= (1.0 + e_of(name)) * np.dot(v_hit, n) * n

        events.append(CollisionEvent(t, "+".join(sorted(approaching)),
                                     p_hit.copy(), v_hit.copy(), v_after.copy()))
        p, v = p_hit, v_after

        if "floor" in approaching and abs(v[2]) < rest_speed:
            settled = True
            break

    return Trajectory(segments, events, gravity, t, settled)
