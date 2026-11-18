"""
Checks for the closed-form solver (rwm.dynamics.collision).

Three independent kinds of evidence, in increasing strength:
  1. Hand-derived answers for canonical shots (pure algebra, no simulation).
  2. A closed-form multi-bounce series (checks for drift across many events).
  3. Cross-checks against the brute-force reference simulator, an
     implementation that shares no collision logic with the solver.
"""

import numpy as np
import pytest

from src.rwm.geometry.court import CourtGeometry
from src.rwm.dynamics.state import BallState
from src.rwm.dynamics.collision import simulate
from src.rwm.dynamics.reference_sim import BruteForceReference

G = 9.81
E = 0.9
COURT = CourtGeometry(width=6.096, length=12.192, height=6.096)
R = BallState(np.zeros(3), np.zeros(3)).radius


def ball(p, v):
    return BallState(np.array(p, dtype=float), np.array(v, dtype=float))

# ---------------------------------------------------------------- 1. hand-derived
def test_floor_drop_time_and_rebound():
    h = 2.0 - R
    traj = simulate(ball([3, 6, 2.0], [0, 0, 0]), COURT, 2.0, gravity=G, restitution=E)
    ev = traj.events[0]
    t_expected = np.sqrt(2 * h / G)
    assert ev.plane == "floor"
    assert ev.time == pytest.approx(t_expected, rel=1e-12)
    assert ev.velocity_before[2] == pytest.approx(-G * t_expected, rel=1e-12)
    assert ev.velocity_after[2] == pytest.approx(E * G * t_expected, rel=1e-12)
    assert ev.position[2] == R


def test_front_wall_shot():
    speed, y0, z0 = 20.0, 10.0, 3.0
    traj = simulate(ball([3, y0, z0], [0, -speed, 0]), COURT, 2.0, gravity=G, restitution=E)
    ev = traj.events[0]
    t_expected = (y0 - R) / speed
    assert ev.plane == "front_wall"
    assert ev.time == pytest.approx(t_expected, rel=1e-12)
    assert ev.position[1] == R
    assert ev.position[2] == pytest.approx(z0 - 0.5 * G * t_expected ** 2, rel=1e-12)
    # only the normal component flips and scales; the rest is untouched
    assert ev.velocity_after[1] == pytest.approx(E * speed, rel=1e-12)
    assert ev.velocity_after[0] == 0.0
    assert ev.velocity_after[2] == pytest.approx(ev.velocity_before[2], rel=1e-12)


def test_tangential_components_untouched_by_side_wall():
    traj = simulate(ball([5.0, 6, 3.0], [8.0, 2.0, 1.0]), COURT, 2.0, gravity=G, restitution=E)
    ev = traj.events[0]
    assert ev.plane == "right_wall"
    assert ev.velocity_after[0] == pytest.approx(-E * ev.velocity_before[0], rel=1e-12)
    assert ev.velocity_after[1] == pytest.approx(ev.velocity_before[1], rel=1e-12)
    assert ev.velocity_after[2] == pytest.approx(ev.velocity_before[2], rel=1e-12)


def test_ceiling_hit_takes_the_first_crossing():
    z0, vz = 3.0, 9.0
    traj = simulate(ball([3, 6, z0], [0, 0, vz]), COURT, 3.0, gravity=G, restitution=E)
    ev = traj.events[0]
    top = COURT.height - R
    assert ev.plane == "ceiling"
    # plugging the event time back into the equations of motion lands on the plane...
    assert z0 + vz * ev.time - 0.5 * G * ev.time ** 2 == pytest.approx(top, abs=1e-12)
    # ...on the way up (the later root would be the exit), and just before it the ball is below
    assert ev.velocity_before[2] > 0
    t_before = ev.time - 1e-6
    assert z0 + vz * t_before - 0.5 * G * t_before ** 2 < top
    assert ev.velocity_after[2] == pytest.approx(-E * ev.velocity_before[2], rel=1e-12)


def test_ceiling_not_reached_means_floor_first():
    traj = simulate(ball([3, 6, 3.0], [0, 0, 5.0]), COURT, 3.0, gravity=G, restitution=E)
    assert traj.events[0].plane == "floor"


def test_initial_state_outside_court_is_rejected():
    with pytest.raises(ValueError):
        simulate(ball([3, 6, 0.0], [0, 0, 0]), COURT, 1.0)  # center below the floor inset


# ------------------------------------------------------ edges and corners (ties)

def _aimed_at_edge_or_vertex(include_floor):
    """Start so that front wall, left wall (and optionally the floor) are all
    reached at exactly t = T."""
    T, a = 0.5, 3.0
    x0 = R + a * T
    y0 = R + a * T
    z0 = (R + 0.5 * G * T ** 2) if include_floor else 3.0
    return T, a, ball([x0, y0, z0], [-a, -a, 0.0])


def test_edge_hit_groups_two_planes_and_decouples():
    T, a, b = _aimed_at_edge_or_vertex(include_floor=False)
    traj = simulate(b, COURT, 1.0, gravity=G, restitution=E)
    ev = traj.events[0]
    assert ev.plane == "front_wall+left_wall"
    assert ev.time == pytest.approx(T, rel=1e-9)
    assert ev.velocity_after[0] == pytest.approx(E * a)
    assert ev.velocity_after[1] == pytest.approx(E * a)
    assert ev.velocity_after[2] == pytest.approx(ev.velocity_before[2])


def test_vertex_hit_groups_three_planes():
    T, a, b = _aimed_at_edge_or_vertex(include_floor=True)
    traj = simulate(b, COURT, 1.0, gravity=G, restitution=E)
    ev = traj.events[0]
    assert ev.plane == "floor+front_wall+left_wall"
    assert ev.time == pytest.approx(T, rel=1e-9)
    assert ev.velocity_after == pytest.approx([E * a, E * a, E * G * T], rel=1e-9)


def test_near_simultaneous_hits_within_tolerance_are_grouped():
    """Hits 1e-10 s apart (rounding-level) belong to one contact set; hits a
    clearly resolvable time apart stay separate events."""
    T, a, b = _aimed_at_edge_or_vertex(include_floor=False)
    near = ball([b.position[0] + a * 1e-10, b.position[1], b.position[2]], b.velocity)
    far = ball([b.position[0] + a * 1e-3, b.position[1], b.position[2]], b.velocity)
    assert simulate(near, COURT, 1.0, gravity=G, restitution=E).events[0].plane == "front_wall+left_wall"
    far_events = simulate(far, COURT, 1.0, gravity=G, restitution=E).events
    assert [far_events[0].plane, far_events[1].plane] == ["front_wall", "left_wall"]


def test_simultaneous_equals_sequential_resolution():
    """The decoupling claim itself: resolving the planes one after another
    (either order) gives the same velocity as the simultaneous formula."""
    v = np.array([-3.0, -3.0, -4.9])
    nx, ny, nz = np.eye(3)

    def reflect(vec, n):
        return vec - (1 + E) * np.dot(vec, n) * n

    simultaneous = v - sum((1 + E) * np.dot(v, n) * n for n in (nx, ny, nz))
    seq_a = reflect(reflect(reflect(v, nx), ny), nz)
    seq_b = reflect(reflect(reflect(v, nz), nx), ny)
    assert simultaneous == pytest.approx(seq_a, abs=1e-12)
    assert simultaneous == pytest.approx(seq_b, abs=1e-12)


# ------------------------------------------------ 2. closed-form multi-bounce series

def test_ten_floor_bounces_match_geometric_series_without_drift():
    """Drop from height h: impact speed v1 = sqrt(2 g h); after n bounces the
    speed is e^n v1, so  T_1 = v1/g  and  T_{n+1} = T_n + 2 e^n v1 / g."""
    h = 2.0 - R
    v1 = np.sqrt(2 * G * h)
    expected = [v1 / G]
    for n in range(1, 10):
        expected.append(expected[-1] + 2 * E ** n * v1 / G)
    traj = simulate(ball([3, 6, 2.0], [0, 0, 0]), COURT, 30.0, gravity=G, restitution=E)
    times = [ev.time for ev in traj.events[:10]]
    assert times == pytest.approx(expected, rel=1e-9)


def test_dropped_ball_eventually_settles():
    traj = simulate(ball([3, 6, 2.0], [0, 0, 0]), COURT, 60.0, gravity=G, restitution=E)
    assert traj.settled
    assert traj.t_end < 60.0
    assert traj.t_end == pytest.approx(
        np.sqrt(2 * (2.0 - R) / G) * (1 + E) / (1 - E), rel=1e-2)  # Zeno total time


# ------------------------------------------- 3. cross-check vs. brute-force reference

def _group_reference_events(events, window=2e-3):
    """Brute-force emits one event per plane per step; group those within `window`."""
    groups = []
    for ev in events:
        if groups and ev.time - groups[-1][-1].time <= window:
            groups[-1].append(ev)
        else:
            groups.append([ev])
    return [("+".join(sorted(e.plane for e in g)), g[0].time, g[-1].velocity_after) for g in groups]


def test_oblique_multi_surface_shot_matches_brute_force():
    start = ball([2.0, 9.0, 1.5], [7.0, -16.0, 2.0])
    dur, dt = 1.5, 2e-5
    traj = simulate(start, COURT, dur, gravity=G, restitution=E)
    ref = BruteForceReference(COURT, gravity=G, restitution=E, dt=dt)
    times, positions, ref_events = ref.simulate(start, dur)
    grouped = _group_reference_events(ref_events)

    assert len(traj.events) == len(grouped) >= 4
    for ev, (plane, t_ref, v_ref) in zip(traj.events, grouped):
        assert ev.plane == plane
        assert ev.time == pytest.approx(t_ref, abs=3e-4)
        assert ev.velocity_after == pytest.approx(v_ref, abs=5e-3)

    sample = np.linspace(0.0, dur - 2 * dt, 60)
    idx = np.round(sample / dt).astype(int)
    assert traj.positions_at(sample) == pytest.approx(positions[idx], abs=5e-3)


def test_vertex_hit_matches_brute_force():
    T, a, b = _aimed_at_edge_or_vertex(include_floor=True)
    dur, dt = T + 0.05, 2e-5
    traj = simulate(b, COURT, dur, gravity=G, restitution=E)
    ref = BruteForceReference(COURT, gravity=G, restitution=E, dt=dt)
    _, positions, ref_events = ref.simulate(b, dur)
    grouped = _group_reference_events(ref_events)

    assert len(grouped) == 1
    plane, t_ref, v_ref = grouped[0]
    assert plane == traj.events[0].plane
    assert traj.events[0].time == pytest.approx(t_ref, abs=3e-4)
    assert traj.events[0].velocity_after == pytest.approx(v_ref, abs=5e-3)
    assert traj.state_at(dur)[0] == pytest.approx(positions[-1], abs=5e-3)


def test_reference_error_shrinks_linearly_with_timestep():
    """Checks the checker: the brute-force reference is first-order accurate,
    so halving dt should halve its error against the exact closed form."""
    start = ball([3, 6, 2.0], [0, 0, 0])
    errors = []
    for dt in (1e-4, 5e-5):
        ref = BruteForceReference(COURT, gravity=G, restitution=E, dt=dt)
        times, positions, _ = ref.simulate(start, 0.5)  # before the first bounce
        z_exact = 2.0 - 0.5 * G * times[-1] ** 2
        errors.append(abs(positions[-1][2] - z_exact))
    assert errors[0] / errors[1] == pytest.approx(2.0, rel=0.05)
