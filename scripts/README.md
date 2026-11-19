One-off experiment, plotting, or exploration scripts go here -- anything
that isn't part of the reusable package (`rwm/`) or an automated check
(`tests/`).

- `synthetic_calibration_demo.py` -- dry-run the full calibration pipeline on simulated data.
- `calibrate_camera.py` -- calibrate the real camera from a court visit's landmarks + observations.
- `make_sim_shots.py` -- ball trajectories (closed-form solver) for the Blender renderer.
- `sim_experiment.py` -- end-to-end experiment on a rendered dataset (E0-E4; simulation only).
- `mujoco_bounce_check.py` -- MuJoCo ball vs the rwm solver (independent-engine check; needs `pip install mujoco`).
- `run_interception.py` -- closed loop in MuJoCo: opponent shot, simulated ZED, EKF, planner, floating racquet.
- `view_interception.py` -- watch one rally in the MuJoCo viewer.
- `record_interception.py` -- save one rally as a GIF (plus contact still and racquet close-up).
