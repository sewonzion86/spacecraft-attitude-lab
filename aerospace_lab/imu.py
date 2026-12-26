from __future__ import annotations

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class ImuModel:
    accel_bias_mps2: np.ndarray
    gyro_bias_radps: np.ndarray
    accel_noise_std_mps2: float
    gyro_noise_std_radps: float

    def measure(self, specific_force_b_mps2: np.ndarray, omega_b_radps: np.ndarray,
                rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        accel = specific_force_b_mps2 + self.accel_bias_mps2 + rng.normal(0.0, self.accel_noise_std_mps2, 3)
        gyro = omega_b_radps + self.gyro_bias_radps + rng.normal(0.0, self.gyro_noise_std_radps, 3)
        return accel, gyro
