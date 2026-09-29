"""
Deliberately dumb, independent reference simulator.

Not the runtime collision method -- exists purely to check
rwm.dynamics.collision (the closed-form solver) against. Per the project
plan: two very different implementations agreeing is real evidence; one
method checking itself is not.

Checks all six court planes every step, so it needed no changes to also
serve as the corner-case reference -- see docs/ARCHITECTURE.md.
"""

import numpy as np

from rwm.dynamics.state import BallState, CollisionEvent


class BruteForceReference:
    def __init__(self, court, gravity: float = 9.81,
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
            state.velocity[2] -= self.gravity * self.dt
            state.position = state.position + state.velocity * self.dt
            t += self.dt

            dists = self.court.plane_distances(state.position)
            for plane_name, dist in dists.items():
                if dist < state.radius:
                    n = normals[plane_name]
                    v_before = state.velocity.copy()

                    penetration = state.radius - dist
                    state.position = state.position + n * penetration

                    v_n = np.dot(state.velocity, n)
                    if v_n < 0:
                        state.velocity = state.velocity - (1 + self.restitution) * v_n * n
                        events.append(CollisionEvent(
                            t, plane_name, state.position.copy(),
                            v_before, state.velocity.copy()))

            times.append(t)
            positions.append(state.position.copy())

        return np.array(times), np.array(positions), events
