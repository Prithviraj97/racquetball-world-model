# Racquetball World Model

Geometry-grounded 3D perception and collision-dynamics system for a
racquetball court, extending prior physics-guided ball-tracking work with a
calibrated court model, multi-surface/corner-aware collision dynamics, and a
principled probabilistic state estimator.

## Layout

Each package maps to one piece of the project plan, so "where does X go" is
a lookup, not a guess.

| Package | Maps to | Status |
|---|---|---|
| `rwm/geometry/` | Court world model + camera calibration (weeks 1-2) | `court.py` in progress |
| `rwm/dynamics/` | Collision physics: closed-form runtime solver + independent validator (weeks 3-6) | `state.py`, `reference_sim.py` done; `collision.py` next |
| `rwm/estimation/` | Probabilistic state estimator (weeks 7-8) | not started |
| `rwm/perception/` | Integration point for the existing YOLOv8 + ZED detection/depth pipeline | not started |
| `rwm/evaluation/` | Unit-consistent metrics, ablations, ground-truth methodology (week 8+) | not started |
| `rwm/robotics/` | Action-conditioned planning / interception (month 5) | not started |

`tests/` holds automated checks -- most importantly, the closed-form-vs-
brute-force cross-checks that are the actual correctness evidence for the
collision math, not just a demo.

`scripts/` is for one-off experiment or plotting scripts that don't belong
in the package itself.

`docs/ARCHITECTURE.md` has the design decisions worth remembering
(coordinate convention, why the validator is a separate implementation from
the runtime solver, etc.) so they don't have to be re-derived later.

## A structural rule worth keeping

`rwm/dynamics/reference_sim.py` (the brute-force checker) and
`rwm/dynamics/collision.py` (the real runtime solver, once it exists) must
stay two genuinely independent implementations. Don't let them share
collision-detection code, even to avoid duplication -- the whole point of
the validator is that it doesn't know anything the runtime solver knows.

## Setup

```bash
pip install -e ".[dev]"
pytest
```
