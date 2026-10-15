# Design notes

## Coordinate convention

World frame, origin at the front-wall / left-wall / floor corner.

- x in [0, width]: left wall x=0, right wall x=width
- y in [0, length]: front wall y=0, back wall y=length
- z in [0, height]: floor z=0, ceiling z=height (z is up; gravity acts along -z)

## Why the validator and the runtime solver are separate implementations

`rwm/dynamics/reference_sim.py` is a deliberately dumb, small-timestep,
brute-force simulator that checks every plane at every step. It exists only
to validate `rwm/dynamics/collision.py` (the real closed-form runtime
method) against something independently implemented. If the two shared
logic, agreement between them would prove nothing -- two very different
methods landing on the same answer is real evidence; one method checking
itself is not.

Because the brute-force reference already checks all six planes uniformly,
it needed no changes to also serve as the week 5 corner-case reference.

## Runtime vs. validator, at a glance

- **Runtime** (`collision.py`): analytically solve for the next collision
  time under constant gravity, jump straight to it, apply the restitution
  response, repeat. No timestep integration at runtime.
- **Validator** (`reference_sim.py`): tiny fixed timesteps, checks all six
  planes every step, never used at runtime.

## Closed-form solver (`rwm/dynamics/collision.py`)

- **Inset box.** The ball center is collided against the court shrunk by the
  ball radius (`CourtGeometry.inset_planes`), so a contact is the center
  reaching a face. This is what prevents the ball visually clipping a wall.
- **Event-driven.** Free flight is an exact parabola; the next hit time is a
  closed-form root per plane (linear for walls, quadratic for floor/ceiling).
  The earliest wins; advance, respond, repeat. No timestep error.
- **Edges and corners.** Planes whose hit times agree within `tie_tol` form
  one contact set and are resolved together. Orthogonal normals make the
  frictionless response decouple (simultaneous == sequential, in any order;
  tested). Friction/spin would couple them -- that is where complementarity
  (LCP) is needed, and it is not implemented yet.
- **Settling.** Floor bounces form a Zeno sequence; the run stops once the
  rebound speed drops below `rest_speed` and `Trajectory.settled` is True.
  There is no rolling/sliding model after that.
- **Shared data, not shared logic.** The solver and the reference both read
  plane definitions from `CourtGeometry`, but detection and response logic
  are implemented separately. If a plane definition were wrong, both would be;
  `tests/test_geometry.py` guards that.

## Evidence the solver is correct (`tests/test_collision.py`)

1. Hand-derived answers for floor drop, front-wall shot, ceiling first-crossing.
2. Ten-bounce closed-form series (drift check, 1e-9 relative).
3. Cross-checks against the brute-force reference on an oblique four-surface
   shot and a three-plane vertex hit.
4. A convergence test on the reference itself (halving dt halves its error).
