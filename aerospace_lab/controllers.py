from __future__ import annotations

from dataclasses import dataclass
import numpy as np

@dataclass
class PID:
    kp: np.ndarray
    ki: np.ndarray
    kd: np.ndarray
    integral_limit: float
    integral: np.ndarray

    @classmethod
    def attitude_default(cls) -> "PID":
        return cls(np.array([0.24, 0.24, 0.16]), np.array([0.015, 0.015, 0.01]),
                   np.array([0.10, 0.10, 0.07]), 0.25, np.zeros(3))

    def update(self, error: np.ndarray, measured_rate: np.ndarray, dt_s: float) -> np.ndarray:
        self.integral = np.clip(self.integral + error * dt_s, -self.integral_limit, self.integral_limit)
        return self.kp * error + self.ki * self.integral - self.kd * measured_rate
