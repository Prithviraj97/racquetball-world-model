"""
Racquetball World Model -- Physics Validator scaffold (weeks 3-4).

Two independent pieces:
  1. CourtGeometry + BallState -- the shared representation everything else
     (the runtime closed-form solver, this validator, and later the
     estimator's process model) will build on.
  2. BruteForceReference -- a deliberately dumb, small-timestep simulator
     used ONLY to check the closed-form collision solver against. It is
     never used at runtime.

Why the brute-force method checks all six planes every step, not just one
wall: this is what lets it double as the week 5 corner-case reference with
no changes. A corner is nothing special to this method -- it's just two of
the six checks tripping in the same, or an adjacent, step.

Coordinate convention (matches the earlier world-model discussion):
  world frame, origin at the front-wall / left-wall / floor corner.
  x in [0, width]   (left wall x=0, right wall x=width)
  y in [0, length]  (front wall y=0, back wall y=length)
  z in [0, height]  (floor z=0, ceiling z=height)
  z is up; gravity acts along -z.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class CourtGeometry:
    """Axis-aligned box representation of the court: six orthogonal planes,
    chosen so each face collapses to a single scalar bound."""
    width: float   # x extent (left / right walls)
    length: float  # y extent (front / back walls)
    height: float  # z extent (floor / ceiling)

    def plane_distances(self, position: np.ndarray) -> dict:
        """Signed distance from `position` to each of the six bounding
        planes. Positive means inside the court."""
        x, y, z = position
        return {
            "left_wall":  x,
            "right_wall": self.width - x,
            "front_wall": y,
            "back_wall":  self.length - y,
            "floor":      z,
            "ceiling":    self.height - z,
        }

    def normals(self) -> dict:
        """Inward-pointing unit normal for each plane -- used to reflect the
        outward velocity component during a collision response."""
        return {
            "left_wall":  np.array([1.0, 0.0, 0.0]),
            "right_wall": np.array([-1.0, 0.0, 0.0]),
            "front_wall": np.array([0.0, 1.0, 0.0]),
            "back_wall":  np.array([0.0, -1.0, 0.0]),
            "floor":      np.array([0.0, 0.0, 1.0]),
            "ceiling":    np.array([0.0, 0.0, -1.0]),
        }


@dataclass
class BallState:
    position: np.ndarray  # (3,) meters, world frame
    velocity: np.ndarray  # (3,) m/s, world frame
    radius: float = 0.0286  # ~regulation racquetball radius (m) -- confirm against your ball

    def copy(self) -> "BallState":
        return BallState(self.position.copy(), self.velocity.copy(), self.radius)


@dataclass
class CollisionEvent:
    time: float
    plane: str
    position: np.ndarray
    velocity_before: np.ndarray
    velocity_after: np.ndarray


class BruteForceReference:
    """Deliberately dumb, independent reference simulator.

    Not the runtime collision method -- exists purely to check the
    closed-form solver against. Per the plan: two very different
    implementations agreeing is real evidence; one method checking itself
    is not.
    """

    def __init__(self, court: CourtGeometry, gravity: float = 9.81,
                 restitution: float = 0.95, dt: float = 1e-5):
        self.court = court
        self.gravity = gravity
        self.restitution = restitution
        self.dt = dt

    def simulate(self, initial: BallState, duration: float):
        """Forward-simulate with tiny fixed timesteps (symplectic Euler --
        no cleverness, on purpose). Returns (times, positions, events)."""
        state = initial.copy()
        t = 0.0
        times = [t]
        positions = [state.position.copy()]
        events = []

        normals = self.court.normals()
        n_steps = int(duration / self.dt)

        for _ in range(n_steps):
            # constant-gravity update
            state.velocity[2] -= self.gravity * self.dt
            state.position = state.position + state.velocity * self.dt
            t += self.dt

            # check every plane, every step
            dists = self.court.plane_distances(state.position)
            for plane_name, dist in dists.items():
                if dist < state.radius:
                    n = normals[plane_name]
                    v_before = state.velocity.copy()

                    # push the ball's surface back to exactly touch the
                    # plane -- avoids the "visibly clipped into the wall" bug
                    penetration = state.radius - dist
                    state.position = state.position + n * penetration

                    v_n = np.dot(state.velocity, n)
                    if v_n < 0:  # only resolve if still moving into the plane
                        state.velocity = state.velocity - (1 + self.restitution) * v_n * n
                        events.append(CollisionEvent(
                            t, plane_name, state.position.copy(),
                            v_before, state.velocity.copy()))

            times.append(t)
            positions.append(state.position.copy())

        return np.array(times), np.array(positions), events


if __name__ == "__main__":
    # Sanity check: free fall to the floor has an exact closed form,
    # d = 0.5 * g * t^2  =>  t = sqrt(2 * d / g).
    # This checks the brute-force reference *itself* before trusting it for
    # anything else -- the "check the checker" step from the plan.

    # ~20x40x20 ft regulation court, in meters -- placeholder until calibrated
    court = CourtGeometry(width=6.10, length=12.20, height=6.10)
    ball = BallState(position=np.array([3.0, 6.0, 2.0]),
                      velocity=np.array([0.0, 0.0, 0.0]))

    sim = BruteForceReference(court, restitution=0.95, dt=1e-5)
    times, positions, events = sim.simulate(ball, duration=1.0)

    drop_height = 2.0 - ball.radius
    t_expected = np.sqrt(2 * drop_height / sim.gravity)
    t_actual = events[0].time if events else None

    print(f"expected floor impact time: {t_expected:.5f} s")
    if t_actual is not None:
        print(f"brute-force impact time:    {t_actual:.5f} s")
        print(f"error:                      {abs(t_expected - t_actual) * 1000:.3f} ms")
        v_before = events[0].velocity_before
        v_after = events[0].velocity_after
        print(f"impact speed: {abs(v_before[2]):.4f} m/s -> "
              f"rebound speed: {abs(v_after[2]):.4f} m/s "
              f"(ratio {abs(v_after[2]) / abs(v_before[2]):.4f}, expect {sim.restitution})")
    else:
        print("no collision detected -- check duration / geometry")
