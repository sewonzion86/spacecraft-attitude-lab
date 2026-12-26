import numpy as np
import pytest

from aerospace_lab.flights import navigate, random_turns, turn_to
from aerospace_lab.lqr import attitude_lqr_gain, closed_loop_eigenvalues
from aerospace_lab.math3d import error_vector, from_axis_angle, rotate_body_to_inertial, rotate_inertial_to_body
from aerospace_lab.models import Actuator, RigidBody, VehicleState
from aerospace_lab.monte_carlo import run_attitude_monte_carlo
from aerospace_lab.sixdof import derivative, rk4_step
from hop_and_land import fly
from make_charts import first_error


def coast(inertia, rate, seconds, dt=0.002):
    body = RigidBody(1.0, np.diag(inertia))
    x = VehicleState(np.zeros(3), np.array([3.0, -2.0, 1.0]), np.array([1.0, 0, 0, 0]), np.array(rate, float), np.zeros(3)).pack()
    for _ in range(round(seconds / dt)):
        x = rk4_step(lambda y: derivative(body, Actuator(), np.zeros(3), np.zeros(3), np.zeros(3), y), x, dt)
    return VehicleState.unpack(x)


def test_quaternion_turns_body_axes_the_right_way():
    q = from_axis_angle([0, 0, 1], np.pi / 2)
    np.testing.assert_allclose(rotate_body_to_inertial(q, np.array([1.0, 0, 0])), [0, 1, 0], atol=1e-12)
    v = np.array([0.3, -2.0, 1.1])
    np.testing.assert_allclose(rotate_inertial_to_body(q, rotate_body_to_inertial(q, v)), v, atol=1e-12)


def test_constant_rate_gives_the_expected_angle():
    s = coast([1, 1, 1], [0, 0, 0.5], 2.0)
    np.testing.assert_allclose(rotate_body_to_inertial(s.quaternion_ib, np.array([1.0, 0, 0])), [np.cos(1), np.sin(1), 0], atol=1e-9)
    np.testing.assert_allclose(s.position_i_m, [6, -4, 2], atol=1e-9)


def test_free_tumbling_keeps_angular_momentum_and_energy():
    inertia, rate = np.array([0.24, 0.28, 0.18]), np.array([0.5, -0.8, 0.3])
    s = coast(inertia, rate, 10.0)
    np.testing.assert_allclose(rotate_body_to_inertial(s.quaternion_ib, inertia * s.omega_b_radps), inertia * rate, atol=1e-7)
    assert np.dot(inertia, s.omega_b_radps ** 2) == pytest.approx(np.dot(inertia, rate ** 2), rel=1e-8)


def test_symmetric_body_precesses_at_the_exact_rate():
    transverse, axial, spin, seconds = 0.3, 0.2, 2.0, 5.0
    s = coast([transverse, transverse, axial], [0.1, 0, spin], seconds)
    turn = (axial - transverse) / transverse * spin * seconds
    np.testing.assert_allclose(s.omega_b_radps, [0.1 * np.cos(turn), 0.1 * np.sin(turn), spin], atol=1e-7)


def test_error_vector_is_the_turn_that_is_left():
    target = from_axis_angle([1, 2, -1], 1.1)
    step = np.array([0.02, -0.01, 0.03])
    from aerospace_lab.math3d import conjugate, multiply
    actual = multiply(target, conjugate(from_axis_angle(step, np.linalg.norm(step))))
    np.testing.assert_allclose(error_vector(target, actual), step, atol=1e-5)


def test_controller_reaches_any_target():
    for target, start in random_turns(3, 60.0, seed=3):
        assert turn_to(target, start)["error_deg"][-1] < 0.6


def test_first_version_only_worked_for_one_target():
    level, tilted = np.array([1.0, 0, 0, 0]), from_axis_angle([0, 1, 0], np.radians(30))
    assert turn_to(level, tilted, error=first_error)["error_deg"][-1] < 0.6
    target, start = random_turns(1)[0]
    assert turn_to(target, start, error=first_error)["error_deg"][-1] > 30


def test_lqr_is_stable_and_faster():
    inertia = np.diag([0.24, 0.28, 0.18])
    assert np.real(closed_loop_eigenvalues(inertia, attitude_lqr_gain(inertia))).max() < 0
    target, start = random_turns(1, 90.0, seed=4)[0]
    at_6_s = {law: turn_to(target, start, 6.0, law=law)["error_deg"][-1] for law in ("pid", "lqr")}
    assert at_6_s["lqr"] < 0.3 < 5 < at_6_s["pid"]


def test_random_inertia_does_not_upset_the_lqr():
    assert np.degrees(run_attitude_monte_carlo(samples=12, seed=4)["final_error_rad"]).max() < 0.1


def test_filter_beats_the_position_fixes_and_finds_the_bias():
    r = navigate()
    late = r["time_s"] > 20
    filtered = np.sqrt(np.mean(np.sum((r["estimate"] - r["truth"])[late, :3] ** 2, axis=1)))
    raw = np.sqrt(np.nanmean(np.sum((r["fixes"] - r["truth"][:, :3])[late] ** 2, axis=1)))
    assert filtered < raw / 1.8
    np.testing.assert_allclose(r["bias_estimate"][-1], r["bias"], atol=0.005)


def test_the_hop_ends_softly():
    log = fly()
    assert log[-1][0] == pytest.approx(17.0, abs=0.1)
    assert -0.1 < log[-1][2] < 0
