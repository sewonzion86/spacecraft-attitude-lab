from __future__ import annotations

from collections.abc import Callable
import numpy as np

from .math3d import multiply
from .models import Actuator, RigidBody, VehicleState


def derivative(body: RigidBody, actuator: Actuator, command: np.ndarray,
               external_force_i_n: np.ndarray, external_torque_b_nm: np.ndarray,
               state_vector: np.ndarray) -> np.ndarray:
    state = VehicleState.unpack(state_vector)
    inertia = body.inertia_kg_m2
    omega = state.omega_b_radps
    qdot = 0.5 * multiply(state.quaternion_ib, np.array([0.0, *omega]))
    total_torque = state.actuator_torque_b_nm + external_torque_b_nm
    omega_dot = np.linalg.solve(inertia, total_torque - np.cross(omega, inertia @ omega))
    torque_dot = actuator.derivative(state.actuator_torque_b_nm, command)
    return np.concatenate((state.velocity_i_mps, external_force_i_n / body.mass_kg,
                           qdot, omega_dot, torque_dot))


def rk4_step(rhs: Callable[[np.ndarray], np.ndarray], state: np.ndarray, dt_s: float) -> np.ndarray:
    k1 = rhs(state)
    k2 = rhs(state + 0.5 * dt_s * k1)
    k3 = rhs(state + 0.5 * dt_s * k2)
    k4 = rhs(state + dt_s * k3)
    updated = state + dt_s * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    updated[6:10] /= np.linalg.norm(updated[6:10])
    return updated
