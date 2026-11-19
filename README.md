# Racquetball World Model

Geometry-grounded 3D perception and collision-dynamics system for a
racquetball court, extending prior physics-guided ball-tracking work with a
calibrated court model, multi-surface/corner-aware collision dynamics, and a
principled probabilistic state estimator.

## Layout

| Folder | What it is |
|---|---|
| `src/rwm/` | The world model (numpy only): `geometry/` court + camera + calibration, `dynamics/` closed-form impact solver + brute-force checker, `estimation/` EKF, `perception/` color-blob detection, `data/` dataset reader, `robotics/` interception planner |
| `configs/court_physics.json` | **One file for the court, ball, camera and racquet.** MuJoCo, Blender and the rwm scripts all read it. Values marked ASSUMED are to be replaced by court-visit measurements |
| `sim/mujoco/` | MuJoCo physics: court from the config, soft ball contacts with the configured restitution and contact time, air drag, floating racquet |
| `sim/blender/` | Blender renderer: your court .blend + simulated ZED 2i (left/right images, depth) into the dataset layout |
| `sim/config.py` | Reads the config and builds court, camera, ball and MuJoCo contact parameters |
| `scripts/` | Things you run (list below) |
| `tests/` | Automated checks (`pytest`) |
| `docs/` | `ARCHITECTURE.md` (conventions, decisions), `field/` court-visit templates, `sim_results/` saved results |
| `report/` | Course report (`report.tex`, `make_figures.py`) |

`rwm` never imports `sim/`; the scripts connect them. Every script adds the repo and `src/` to
the import path itself, so they run from any folder whether or not `pip install -e .` was done.

## Setup (Windows, conda env)

```
cd racquetball-world-model
pip install -e ".[dev,sim]"
pytest
```

## Running things

| Command (from the repo folder) | What it does |
|---|---|
| `python scripts\view_interception.py` | MuJoCo window, real time: opponent shot, ZED + EKF, racquet returns it (`--view overview/side/player/zed/free`, `--slow 5`, `--seed`, `--perception oracle`, `--no-drag`) |
| `python scripts\run_interception.py --episodes 60 --out sim_out\intercept` | Many rallies, hit/return statistics |
| `python scripts\record_interception.py --view overview --out sim_out\rally.gif` | Save one rally as a GIF plus a contact still and a racquet close-up |
| `python scripts\mujoco_bounce_check.py` | MuJoCo bounce vs the rwm solver |
| `python scripts\make_sim_shots.py --out sim_out\shots.json --after-first 4` | Ball trajectories from MuJoCo (real-world path: drag + soft contacts); `--engine rwm` for the ideal model |
| `"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b -P sim\blender\render_court.py -- --blend <court.blend> --shots sim_out\shots.json --out sim_out\data --motion-blur 0.5 --ball-crop 48` | Render those shots with the simulated ZED 2i |
| `python scripts\sim_experiment.py --data sim_out\data --out sim_out\results` | Calibration, ball detection, impact prediction on the renders |
| `python scripts\synthetic_calibration_demo.py` / `calibrate_camera.py` | Calibration dry run / real court calibration |

Everything under `sim_out/` is generated and not committed.

## A structural rule worth keeping

`rwm/dynamics/reference_sim.py` (the brute-force checker) and
`rwm/dynamics/collision.py` (the runtime solver) must
stay two genuinely independent implementations. Don't let them share
collision-detection code, even to avoid duplication -- the whole point of
the validator is that it doesn't know anything the runtime solver knows.
