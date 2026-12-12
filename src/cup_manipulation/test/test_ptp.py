"""PTP joint trajectory: ends exactly at the goal, starts and stops smoothly, stays in limits."""
import numpy as np
import pytest

pytest.importorskip('control_msgs')                       # needs a ROS 2 environment
from cup_manipulation.motion import ACC_MAX, VEL_MAX, ptp_trajectory  # noqa: E402


def _arrays(traj):
    t = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in traj.points])
    q = np.array([p.positions for p in traj.points])
    v = np.array([p.velocities for p in traj.points])
    a = np.array([p.accelerations for p in traj.points])
    return t, q, v, a


@pytest.mark.parametrize('scale', [0.3, 1.0])
def test_ptp_profile(scale):
    q0 = np.array([4.7, -1.8, -1.0, -1.9, 1.57, -3.14])
    q1 = q0 + np.array([-1.2, 0.4, -0.6, 0.9, 0.0, 2.5])
    t, q, v, a = _arrays(ptp_trajectory(q0, q1, scale))
    assert np.allclose(q[-1], q1, atol=1e-9)                 # ends at the goal
    assert np.allclose(v[-1], 0, atol=1e-9) and np.allclose(a[-1], 0, atol=1e-6)
    assert np.all(np.diff(t) > 0)                            # times increase
    assert np.max(np.abs(v)) <= VEL_MAX * scale * 1.001      # within scaled limits
    assert np.max(np.abs(a)) <= ACC_MAX * scale * 1.001
    # straight line in joint space: every point is q0 + s * (q1 - q0) for one s in [0, 1]
    moving = np.abs(q1 - q0) > 1e-9
    s = (q[:, moving] - q0[moving]) / (q1 - q0)[moving]
    assert np.allclose(q[:, ~moving], q0[~moving])
    assert np.allclose(s, s[:, :1], atol=1e-9) and s.min() >= -1e-9 and s.max() <= 1 + 1e-9


def test_shortest_goal_no_full_turns():
    from cup_manipulation.motion import shortest_goal
    q0 = np.array([-2.12, 4.23, -1.34, -1.32, 1.57, 4.16])     # readings a full turn off
    q1 = np.array([4.71, -1.79, -1.00, -1.93, 1.57, -3.14])    # scan_joints
    g = shortest_goal(q0, q1)
    assert np.all(np.abs(g - q0) < np.pi)                       # no joint turns half a circle+
    assert np.allclose(np.mod(g - q1 + np.pi, 2 * np.pi) - np.pi, 0)   # same pose
    assert abs(g[2]) <= np.pi                                   # elbow stays within +/-pi


def test_wrap():
    from cup_manipulation.motion import wrap
    assert abs(wrap(np.radians(350)) - np.radians(-10)) < 1e-9
    assert abs(wrap(np.radians(-190)) - np.radians(170)) < 1e-9


def test_speed_cap():
    from cup_manipulation.motion import VEL_CAP, ACC_CAP
    q0 = np.zeros(6)
    q1 = np.array([0.5, -1.0, 1.2, 2.0, -2.5, 3.0])
    _, _, v, a = _arrays(ptp_trajectory(q0, q1, 1.0))
    assert np.max(np.abs(v)) <= VEL_CAP * 1.001 and np.max(np.abs(a)) <= ACC_CAP * 1.001


def test_shortest_goal_stays_off_the_limit():
    from cup_manipulation.motion import shortest_goal
    q0 = np.array([4.88, -2.0, -1.8, -1.9, 1.57, -3.14])
    q1 = np.array([4.88, -2.0, -1.8, -1.9, 1.57, 0.02])       # wrist 3 half a turn away
    g = shortest_goal(q0, q1)
    assert abs(g[5] - 0.02) < 1e-9          # not -6.26, which is at the -2pi limit


def test_base_may_go_near_its_limit():
    # Real arm: scan pose base reads 4.71; a stack-side target needs 5.9 (= -0.38 + 2pi).
    from cup_manipulation.motion import shortest_goal
    q0 = np.array([4.71, -1.79, -1.0, -1.93, 1.57, -3.14])
    q1 = np.array([5.9 - 2 * np.pi, -1.79, -1.0, -1.93, 1.57, -3.14])
    assert abs(shortest_goal(q0, q1)[0] - 5.9) < 1e-9
