from __future__ import annotations

import numpy as np
from scipy.linalg import solve_continuous_are

def attitude_lqr_gain(inertia_kg_m2: np.ndarray, q: np.ndarray | None = None,
                      r: np.ndarray | None = None) -> np.ndarray:
    inverse_inertia = np.linalg.inv(inertia_kg_m2)
    zeros = np.zeros((3, 3)); identity = np.eye(3)
    a = np.block([[zeros, identity], [zeros, zeros]])
    b = np.vstack((zeros, inverse_inertia))
    q_matrix = np.diag([10.0, 10.0, 8.0, 2.0, 2.0, 1.5]) if q is None else q
    r_matrix = np.diag([4.0, 4.0, 3.0]) if r is None else r
    p = solve_continuous_are(a, b, q_matrix, r_matrix)
    return np.linalg.solve(r_matrix, b.T @ p)

def closed_loop_eigenvalues(inertia_kg_m2: np.ndarray, gain: np.ndarray) -> np.ndarray:
    zeros = np.zeros((3, 3)); identity = np.eye(3)
    a = np.block([[zeros, identity], [zeros, zeros]])
    b = np.vstack((zeros, np.linalg.inv(inertia_kg_m2)))
    return np.linalg.eigvals(a - b @ gain)
