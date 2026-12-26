from __future__ import annotations

import numpy as np


def normalize(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    if norm == 0:
        raise ValueError("A zero quaternion has no attitude.")
    return q / norm


def multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a0, ax, ay, az = a
    b0, bx, by, bz = b
    return np.array([
        a0 * b0 - ax * bx - ay * by - az * bz,
        a0 * bx + ax * b0 + ay * bz - az * by,
        a0 * by - ax * bz + ay * b0 + az * bx,
        a0 * bz + ax * by - ay * bx + az * b0,
    ])


def conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def rotate_body_to_inertial(q_ib: np.ndarray, vector_b: np.ndarray) -> np.ndarray:
    q = normalize(q_ib)
    return multiply(multiply(q, np.array([0.0, *vector_b])), conjugate(q))[1:]


def rotate_inertial_to_body(q_ib: np.ndarray, vector_i: np.ndarray) -> np.ndarray:
    return rotate_body_to_inertial(conjugate(q_ib), vector_i)


def from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.array([np.cos(angle_rad / 2), *(np.sin(angle_rad / 2) * axis)])


def error_vector(q_target_ib: np.ndarray, q_actual_ib: np.ndarray) -> np.ndarray:
    q_error = multiply(conjugate(normalize(q_actual_ib)), normalize(q_target_ib))
    return 2.0 * np.copysign(1.0, q_error[0]) * q_error[1:]


def angle_between(q_a: np.ndarray, q_b: np.ndarray) -> float:
    q = multiply(conjugate(normalize(q_a)), normalize(q_b))
    return 2.0 * float(np.arctan2(np.linalg.norm(q[1:]), abs(q[0])))
