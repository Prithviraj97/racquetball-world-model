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
