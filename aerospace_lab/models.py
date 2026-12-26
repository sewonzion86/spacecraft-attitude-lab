from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .math3d import normalize

@dataclass(frozen=True)
class RigidBody:
    mass_kg: float
    inertia_kg_m2: np.ndarray

@dataclass
class VehicleState:
    position_i_m: np.ndarray
    velocity_i_mps: np.ndarray
    quaternion_ib: np.ndarray
    omega_b_radps: np.ndarray
    actuator_torque_b_nm: np.ndarray

    def pack(self) -> np.ndarray:
        return np.concatenate((self.position_i_m, self.velocity_i_mps, self.quaternion_ib,
                               self.omega_b_radps, self.actuator_torque_b_nm))

    @classmethod
    def unpack(cls, vector: np.ndarray) -> "VehicleState":
        return cls(vector[0:3], vector[3:6], normalize(vector[6:10]), vector[10:13], vector[13:16])

@dataclass(frozen=True)
class Actuator:
    time_constant_s: float = 0.08
    torque_limit_nm: float = 0.20
    rate_limit_nmps: float = 1.5

    def derivative(self, actual_nm: np.ndarray, command_nm: np.ndarray) -> np.ndarray:
        target = np.clip(command_nm, -self.torque_limit_nm, self.torque_limit_nm)
        raw = (target - actual_nm) / self.time_constant_s
        return np.clip(raw, -self.rate_limit_nmps, self.rate_limit_nmps)

@dataclass(frozen=True)
class Gyro:
    bias_radps: np.ndarray
    noise_std_radps: float

    def measure(self, omega_b_radps: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return omega_b_radps + self.bias_radps + rng.normal(0.0, self.noise_std_radps, 3)
