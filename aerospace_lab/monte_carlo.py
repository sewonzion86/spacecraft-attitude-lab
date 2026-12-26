from __future__ import annotations

import numpy as np
from .lqr import attitude_lqr_gain

def run_attitude_monte_carlo(samples: int = 100, seed: int = 42, duration_s: float = 12.0,
                             dt_s: float = 0.01) -> dict[str, np.ndarray]:
    if samples < 1:
        raise ValueError("samples must be positive")
    rng = np.random.default_rng(seed)
    nominal_inertia = np.diag([0.24, 0.28, 0.18])
    gain = attitude_lqr_gain(nominal_inertia)
    final_errors = np.empty(samples)
    peak_torques = np.empty(samples)
    steps = int(duration_s / dt_s)
    for index in range(samples):
        inertia = nominal_inertia * (1.0 + rng.normal(0.0, 0.08, 3))
        state = np.concatenate((rng.normal(0.0, 0.16, 3), rng.normal(0.0, 0.06, 3)))
        peak = 0.0
        for _ in range(steps):
            torque = np.clip(-gain @ state, -0.20, 0.20)
            peak = max(peak, float(np.linalg.norm(torque)))
            state += dt_s * np.concatenate((state[3:], np.linalg.solve(inertia, torque)))
        final_errors[index] = np.linalg.norm(state[:3])
        peak_torques[index] = peak
    return {"final_error_rad": final_errors, "peak_torque_nm": peak_torques}
