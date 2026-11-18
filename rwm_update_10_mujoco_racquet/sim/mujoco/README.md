# MuJoCo simulation (independent physics + robot)

`pip install mujoco` in the conda env (CPU is enough). `rwm` never imports this folder.

- `court_env.py`: court box from rwm's CourtGeometry, ball with soft contacts tuned to e = 0.83 in a
  100-inch drop (about 3 ms contacts), explicit quadratic drag (assumed Cd 0.47), frictionless by default,
  and a kinematic floating racquet (25 cm head) whose pose and velocity are set every step.
- `python scripts/mujoco_bounce_check.py`: MuJoCo vs the rwm solver with drag off.
- `python scripts/run_interception.py --episodes 60 --out sim_out/intercept`: closed-loop episodes,
  oracle vs EKF perception, drag off/on. Racquet limits: `--vmax` (m/s), `--amax` (m/s^2).
