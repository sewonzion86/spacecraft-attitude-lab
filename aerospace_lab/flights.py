from __future__ import annotations

import numpy as np

from .controllers import PID
from .estimation import PositionAidedInertialEKF
from .imu import ImuModel
from .lqr import attitude_lqr_gain
from .math3d import angle_between, error_vector, from_axis_angle, multiply, normalize
from .models import Actuator, Gyro, RigidBody, VehicleState
from .sixdof import derivative, rk4_step

BODY = RigidBody(12.0, np.diag([0.24, 0.28, 0.18]))


def turn_to(target_ib: np.ndarray, start_ib: np.ndarray, duration_s: float = 40.0, dt_s: float = 0.01, seed: int = 7, law: str = "pid", error=error_vector) -> dict[str, np.ndarray]:
    actuator, pid, gain = Actuator(), PID.attitude_default(), attitude_lqr_gain(BODY.inertia_kg_m2)
    gyro = Gyro(np.array([0.002, -0.001, 0.0015]), 0.0005)
    rng = np.random.default_rng(seed)
    target = normalize(np.asarray(target_ib, float))
    state = VehicleState(np.zeros(3), np.zeros(3), normalize(np.asarray(start_ib, float)), np.zeros(3), np.zeros(3)).pack()
    times = np.arange(0.0, duration_s + dt_s / 2, dt_s)
    states, commands, error_deg = np.empty((len(times), len(state))), np.zeros((len(times), 3)), np.empty(len(times))
    for k in range(len(times)):
        states[k] = state
        now = VehicleState.unpack(state)
        error_deg[k] = np.degrees(angle_between(target, now.quaternion_ib))
        to_go, rate = error(target, now.quaternion_ib), gyro.measure(now.omega_b_radps, rng)
        command = pid.update(to_go, rate, dt_s) if law == "pid" else gain @ np.concatenate((to_go, -rate))
        commands[k] = command
        state = rk4_step(lambda x: derivative(BODY, actuator, command, np.zeros(3), np.zeros(3), x), state, dt_s)
    return {"time_s": times, "state": states, "command_nm": commands, "error_deg": error_deg}


def random_turns(n: int = 12, angle_deg: float = 30.0, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    turns = []
    for _ in range(n):
        target = normalize(rng.normal(size=4))
        turns.append((target, multiply(target, from_axis_angle(rng.normal(size=3), np.radians(angle_deg)))))
    return turns


def navigate(duration_s: float = 60.0, dt_s: float = 0.05, seed: int = 9) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    bias = np.array([0.025, -0.015, 0.01])
    imu = ImuModel(bias, np.zeros(3), 0.03, 0.001)
    kalman = PositionAidedInertialEKF()
    times = np.arange(0.0, duration_s + dt_s / 2, dt_s)
    n = len(times)
    truth, estimate, fixes, bias_estimate = np.zeros((n, 6)), np.zeros((n, 6)), np.full((n, 3), np.nan), np.zeros((n, 3))
    truth[0, 3:] = [2.0, -1.0, 0.5]
    every = round(1.0 / dt_s)
    for k in range(1, n):
        acceleration = np.array([0.10 * np.sin(0.15 * times[k]), 0.06 * np.cos(0.1 * times[k]), 0.0])
        truth[k, :3] = truth[k - 1, :3] + truth[k - 1, 3:] * dt_s + 0.5 * acceleration * dt_s ** 2
        truth[k, 3:] = truth[k - 1, 3:] + acceleration * dt_s
        kalman.predict(imu.measure(acceleration, np.zeros(3), rng)[0], dt_s)
        if k % every == 0:
            fixes[k] = truth[k, :3] + rng.normal(0.0, 2.0, 3)
            kalman.update_position(fixes[k])
        estimate[k], bias_estimate[k] = kalman.state[:6], kalman.state[6:9]
    return {"time_s": times, "truth": truth, "estimate": estimate, "fixes": fixes, "bias": bias, "bias_estimate": bias_estimate}
