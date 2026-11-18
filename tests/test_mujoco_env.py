"""Checks of the MuJoCo court (skipped when MuJoCo is not installed)."""
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from sim.mujoco.court_env import BallParams, CourtSim  # noqa: E402

from rwm.geometry.court import CourtGeometry  # noqa: E402

COURT = CourtGeometry(6.10, 12.19, 6.10)


def test_drop_restitution_matches_prior():
    s = CourtSim(COURT, BallParams(), racquet=False, drag=False)
    s.reset([3.0, 6.0, 2.54 + 0.0286], [0, 0, 0])
    s.run(0.8)
    c = s.contacts[0]
    assert c.geom == "floor" and abs(-c.v_after[2] / c.v_before[2] - 0.83) < 0.01


def test_first_wall_contact_matches_rwm_solver():
    from rwm.dynamics.collision import simulate
    from rwm.dynamics.state import BallState
    p, v = np.array([3.0, 9.5, 1.0]), np.array([0.3, -18.0, 3.0])
    ev = simulate(BallState(p, v), COURT, 1.0, restitution=0.83).events[0]
    s = CourtSim(COURT, BallParams(), racquet=False, drag=False)
    s.reset(p, v)
    s.run(0.6)
    c = s.contacts[0]
    assert c.geom == ev.plane and abs(c.t - ev.time) < 1e-3


def test_racquet_is_placed_in_world_coordinates():
    s = CourtSim(COURT, BallParams(), racquet=True, drag=False)
    s.reset([3.0, 6.0, 1.0], [0, 0, 0], racquet_pos=[1.0, 9.0, 0.7])
    mujoco.mj_forward(s.model, s.data)
    rid = mujoco.mj_name2id(s.model, mujoco.mjtObj.mjOBJ_BODY, "racquet")
    assert np.allclose(s.data.xpos[rid], [1.0, 9.0, 0.7])


def test_drag_slows_the_ball_as_expected():
    bp = BallParams()
    s = CourtSim(COURT, bp, racquet=False, drag=True)
    s.model.opt.gravity[:] = 0
    s.reset([3.0, 11.0, 3.0], [0.0, -20.0, 0.0])
    s.run(0.25)
    v_expected = 20.0 / (1 + bp.k_drag * 20.0 * 0.25)  # v(t) = v0 / (1 + k v0 t)
    assert abs(-s.ball_state()[1][1] - v_expected) < 0.05


def test_config_drives_restitution_and_court():
    from sim import config
    cfg = config.load()
    s = CourtSim(config.court(cfg), config.ball_params(cfg), racquet=False, drag=False)
    s.reset([3.0, 6.0, 2.54 + cfg["ball"]["radius_m"]], [0, 0, 0])
    s.run(0.8)
    c = s.contacts[0]
    assert abs(-c.v_after[2] / c.v_before[2] - cfg["ball"]["restitution"]) < 0.01
    assert config.court(cfg).length == cfg["court_m"][1]
