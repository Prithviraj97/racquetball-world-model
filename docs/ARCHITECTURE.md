# Design notes

## Coordinate convention

World frame, origin at the front-wall / left-wall / floor corner. "Left" is defined
standing at the front wall facing the back wall (so x grows to your right,
y grows toward the back wall, z is up). This frame is right-handed.

Trap: a camera at the back wall looking forward sees the x = 0 wall on the
RIGHT of its image. Landmark labeling must follow this convention, or the
calibration fit becomes a mirrored (left-handed) solution.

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

## Camera model and calibration (`rwm/geometry/`)

- **Camera frame:** OpenCV / ZED "IMAGE" convention (x right, y down, z forward).
- **Pose convention:** stored camera -> world, `X_w = R_wc X_c + t_wc`. `t_wc` is the
  camera center in the court frame.
- **Two estimators on the same landmarks.** `calibrate_pnp` fits the pose to the landmarks'
  pixel positions (DLT start, Levenberg-Marquardt, covariance from the final Jacobian).
  `calibrate_kabsch` fits stereo-depth camera-frame points (3D-3D rigid registration).
  Both are scored on hold-out landmarks by reprojection error in pixels.
- **Why PnP is primary:** depth error grows with range squared; pixels do not.
  On simulated data (below) the gap is large. The real gap must be measured on court data.
- **Rotation parameterisation:** left perturbation `R <- exp(dw) R`. A rotation vector is
  singular near 180 degrees, and a back-wall camera looking at the front wall is near 180 degrees.
- **Guards:** coplanar landmarks are rejected; landmarks that come out behind the camera
  raise an error that names the likely cause (mirrored / left-handed labeling);
  `leave_one_out_errors` points at a single mis-measured landmark.
- **Hold-out discipline:** landmarks flagged `holdout` in the CSV are never used in a fit.

Simulated check (ideal intrinsics, exact landmark coordinates, 0.5 px clicking noise,
stereo depth noise sigma_Z = Z^2 sigma_d / (f B), 300 trials): median camera-center error
0.40 cm for PnP vs 14.2 cm for the depth-based fit; the reported covariance is
statistically consistent (mean NEES 5.87 against an ideal 6.0). These are the numbers
produced by `report/make_figures.py`. Real data adds landmark
measurement error, intrinsics error and real ZED depth behavior, so expect worse.

Workflow: court visit -> filled `landmarks.csv` -> click each landmark's pixel in a calibration
frame -> `observations.csv` -> `scripts/calibrate_camera.py`. Dry run first with
`scripts/synthetic_calibration_demo.py`.
