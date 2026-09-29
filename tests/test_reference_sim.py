import numpy as np
import pytest

from rwm.geometry.court import CourtGeometry
from rwm.dynamics.state import BallState
from rwm.dynamics.reference_sim import BruteForceReference


def _falling_ball():
    court = CourtGeometry(width=6.10, length=12.20, height=6.10)
    ball = BallState(position=np.array([3.0, 6.0, 2.0]),
                      velocity=np.array([0.0, 0.0, 0.0]))
    return court, ball


def test_free_fall_matches_closed_form():
    """The brute-force reference must be trustworthy on its own before it's
    used to check anything else -- this is that check."""
    court, ball = _falling_ball()
    sim = BruteForceReference(court, restitution=0.95, dt=1e-5)

    _, _, events = sim.simulate(ball, duration=1.0)

    drop_height = 2.0 - ball.radius
    t_expected = np.sqrt(2 * drop_height / sim.gravity)

    assert len(events) >= 1
    assert events[0].time == pytest.approx(t_expected, abs=1e-3)


def test_restitution_ratio_on_floor_bounce():
    court, ball = _falling_ball()
    sim = BruteForceReference(court, restitution=0.95, dt=1e-5)

    _, _, events = sim.simulate(ball, duration=1.0)

    v_before = events[0].velocity_before[2]
    v_after = events[0].velocity_after[2]
    ratio = abs(v_after) / abs(v_before)
    assert ratio == pytest.approx(sim.restitution, abs=1e-3)


def test_tangential_velocity_untouched_by_floor_bounce():
    """A collision should only affect the velocity component along the
    plane's normal -- sideways motion should pass through unchanged."""
    court = CourtGeometry(width=6.10, length=12.20, height=6.10)
    ball = BallState(position=np.array([3.0, 6.0, 2.0]),
                      velocity=np.array([2.0, 1.0, 0.0]))
    sim = BruteForceReference(court, restitution=0.95, dt=1e-5)

    _, _, events = sim.simulate(ball, duration=1.0)

    v_before = events[0].velocity_before
    v_after = events[0].velocity_after
    assert v_after[0] == pytest.approx(v_before[0], abs=1e-6)
    assert v_after[1] == pytest.approx(v_before[1], abs=1e-6)
