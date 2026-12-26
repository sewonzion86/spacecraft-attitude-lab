from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

@dataclass
class PositionAidedInertialEKF:
    accel_noise_std_mps2: float = 0.03
    bias_random_walk_std_mps2_sqrt_s: float = 0.001
    position_measurement_std_m: float = 2.0
    state: np.ndarray = field(default_factory=lambda: np.zeros(9))
    covariance: np.ndarray = field(default_factory=lambda: np.diag([25.0] * 3 + [4.0] * 3 + [0.04] * 3))

    def predict(self, specific_force_i_mps2: np.ndarray, dt_s: float) -> None:
        if dt_s <= 0:
            raise ValueError("dt_s must be positive")
        p, v, bias = self.state[:3], self.state[3:6], self.state[6:9]
        corrected_accel = specific_force_i_mps2 - bias
        self.state[:3] = p + v * dt_s + 0.5 * corrected_accel * dt_s**2
        self.state[3:6] = v + corrected_accel * dt_s
        eye = np.eye(3)
        transition = np.block([
            [eye, dt_s * eye, -0.5 * dt_s**2 * eye],
            [np.zeros((3, 3)), eye, -dt_s * eye],
            [np.zeros((3, 3)), np.zeros((3, 3)), eye],
        ])
        accel_q = self.accel_noise_std_mps2**2
        bias_q = self.bias_random_walk_std_mps2_sqrt_s**2
        process = np.zeros((9, 9))
        process[:3, :3] = 0.25 * dt_s**4 * accel_q * eye
        process[:3, 3:6] = process[3:6, :3] = 0.5 * dt_s**3 * accel_q * eye
        process[3:6, 3:6] = dt_s**2 * accel_q * eye
        process[6:9, 6:9] = dt_s * bias_q * eye
        self.covariance = transition @ self.covariance @ transition.T + process

    def update_position(self, position_i_m: np.ndarray) -> np.ndarray:
        h = np.zeros((3, 9)); h[:, :3] = np.eye(3)
        r = self.position_measurement_std_m**2 * np.eye(3)
        innovation = position_i_m - h @ self.state
        innovation_covariance = h @ self.covariance @ h.T + r
        gain = np.linalg.solve(innovation_covariance, h @ self.covariance).T
        self.state = self.state + gain @ innovation
        identity = np.eye(9)
        residual = identity - gain @ h
        self.covariance = residual @ self.covariance @ residual.T + gain @ r @ gain.T
        return innovation
