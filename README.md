# Racquetball World Model (RWM)

A court-grounded world model for racquetball: an explicit court geometry, a camera calibrated to
that geometry, an exact event-driven predictor of wall, floor, ceiling and corner impacts, and an
extended Kalman filter that carries uncertainty through impacts. The long-term goal is a robot that
returns real racquetball shots.

**Status:** every component is verified in simulation (independent-implementation checks, a rendered
ZED 2i camera in Blender, and independent physics in MuJoCo). Nothing has been validated on a real
court yet. Values marked *assumed* in `configs/court_physics.json` are to be replaced by court-visit
measurements.

## What is in the repository

| Path | Contents |
|---|---|
| `src/rwm/geometry/` | Court model (six planes, inset box for the ball center), camera model, ray-plane impact from one pixel, calibration (PnP from pixels, Kabsch from depth, covariance, leave-one-out, guards against mirrored labels) |
| `src/rwm/dynamics/` | Closed-form event-driven impact predictor (`collision.py`) and an independent brute-force simulator used only to check it (`reference_sim.py`) |
| `src/rwm/estimation/` | EKF on ball position and velocity; the impact predictor is its process model, so bounces happen inside the filter; outlier gating; covariance of the predicted impact point |
| `src/rwm/robotics/` | Interception planner: contact point, racquet face normal and speed from a moving-plane impact law, speed/acceleration-limited racquet path |
| `src/rwm/perception/`, `src/rwm/data/` | Color-blob ball and landmark measurement (simulation images), reader for the shared dataset layout |
| `sim/mujoco/` | MuJoCo court built from the same geometry: soft ball contacts tuned to a target restitution and contact time, air drag, a strung racquet model, fixed cameras |
| `sim/blender/` | Blender script that renders a court `.blend` as seen by a ZED 2i (left/right images, depth, exact ground truth) |
| `configs/court_physics.json` | One file for court size, ball, camera, sensor noise and racquet limits, read by every script |
| `scripts/` | Entry points (see below) |
| `tests/` | 60 automated tests, including solver vs brute-force cross-checks, filter consistency (NEES) and MuJoCo checks |
| `docs/` | `ARCHITECTURE.md` (conventions and design decisions), `field/` (court-visit measurement templates) |

`rwm` depends only on NumPy and never imports the simulators; the scripts connect them.

## Coordinate frames

- **Court frame (world).** Origin at the floor corner where the front wall meets the left wall.
  Standing at the front wall and facing the back wall: +x points right (across the court),
  +y points toward the back wall, +z points up. Walls are the planes x = 0, x = W, y = 0, y = L,
  z = 0, z = H, and gravity is (0, 0, -9.81).
- **Camera frame (ZED SDK default, OpenCV convention).** Origin at the left lens: +X right in the
  image, +Y down, +Z forward, in meters. Pixels and depth are measured here.
- **Calibration** finds the rotation R and camera center C with `X_court = R X_camera + C`.
  For a camera on the back wall looking at the front wall, camera +Z is court -y, +X is court -x and
  +Y is court -z.

## Setup

Python 3.10 or newer.

```
git clone https://github.com/Prithviraj97/racquetball-world-model.git
cd racquetball-world-model
pip install -e ".[dev,sim]"
pytest
```

`[sim]` installs MuJoCo and matplotlib. Blender (5.2 used here) is installed separately and runs its
own Python. All scripts also work without `pip install -e .`, from any folder.

## Running

| Command | What it does |
|---|---|
| `python scripts/view_interception.py` | MuJoCo window: an opponent shot, the simulated ZED and EKF, and a racquet that returns it. Options: `--view overview/side/player/zed/free`, `--slow 5`, `--seed N`, `--perception oracle`, `--no-drag` |
| `python scripts/run_interception.py --episodes 40 --out sim_out/intercept` | Many rallies; hit rate, legal-return rate, contact and target errors |
| `python scripts/record_interception.py --view overview --out sim_out/rally.gif` | One rally as a GIF, plus a still at contact and a racquet close-up |
| `python scripts/mujoco_bounce_check.py` | MuJoCo bounce versus the rwm impact predictor |
| `python scripts/make_sim_shots.py --out sim_out/shots.json` | Ball trajectories from MuJoCo for rendering (`--engine rwm` for the ideal model) |
| `blender -b -P sim/blender/render_court.py -- --blend court.blend --shots sim_out/shots.json --out sim_out/data` | Render the shots as seen by the ZED 2i (see `sim/blender/README.md`) |
| `python scripts/sim_experiment.py --data sim_out/data --out sim_out/results` | Calibration, ball detection and impact prediction on rendered data |
| `python scripts/synthetic_calibration_demo.py` | Calibration dry run on simulated landmarks |
| `python scripts/calibrate_camera.py --landmarks ... --observations ... --fx ... --fy ... --cx ... --cy ...` | Calibrate a real camera from court-visit data |

Generated output goes to `sim_out/`, which is not committed.

## Physics model and its known limits

The impact predictor is exact for its model: constant gravity, a point-mass ball, frictionless
impacts with Newton restitution. Because the court's surfaces are mutually perpendicular, a corner
contact reduces to independent reflections at each wall. Known gaps, in order of size:

1. Air drag is not yet in the predictor or filter (about 1.2 m along-track error per court length at 80 m/s). MuJoCo includes it.
2. No friction or spin. A ball that grips a wall can lose up to about 40 % of its sliding speed; the frictionless model predicts no loss.
3. Restitution is constant (0.83, from the 100-inch drop rule), although it falls with impact speed.
4. The simulated racquet is kinematic, with infinite mass, so simulated returns are easier than real ones.
5. The camera is an ideal global-shutter pinhole with assumed noise levels.

## Roadmap

Court visit (court measurements, real calibration, drop tests, high-frame-rate clips, chalk-marked
impacts); drag, speed-dependent restitution and a friction/spin impact model; IMM or particle filters
around bounces; an arm on a mobile base, then reinforcement learning on top of the world model.

## Related work by the author

P. R. Singh et al., *Physics-guided fusion for robust 3D tracking of fast moving racquetball*,
manuscript under review. RWM addresses that tracker's limits: no model of the court, heuristic
fusion without uncertainty, and no robot in the loop.
