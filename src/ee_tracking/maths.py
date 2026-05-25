from __future__ import annotations

import numpy as np


def skew(x: np.ndarray) -> np.ndarray:
    """Return the skew matrix [x] such that [x] @ y = x cross y."""
    x = np.asarray(x, dtype=float).reshape(3)

    return np.array(
        [
            [0.0, -x[2], x[1]],
            [x[2], 0.0, -x[0]],
            [-x[1], x[0], 0.0],
        ],
        dtype=float,
    )


def vee(S: np.ndarray) -> np.ndarray:
    """Inverse of skew() for a 3x3 skew-symmetric matrix."""
    S = np.asarray(S, dtype=float).reshape(3, 3)

    return np.array(
        [
            S[2, 1],
            S[0, 2],
            S[1, 0],
        ],
        dtype=float,
    )


def asym(A: np.ndarray) -> np.ndarray:
    """Skew-symmetric part of a 3x3 matrix."""
    A = np.asarray(A, dtype=float).reshape(3, 3)
    return 0.5 * (A - A.T)


def as_row(x: np.ndarray, width: int | None = None) -> np.ndarray:
    """Represent x as a row covector-like array with shape (1, n)."""
    row = np.asarray(x, dtype=float).reshape(1, -1)

    if width is not None and row.shape[1] != width:
        raise ValueError(f"Expected row width {width}, got shape {row.shape}")

    return row


def clip_vector_norm(x: np.ndarray, max_norm: float | None) -> np.ndarray:
    """Clip vector by Euclidean norm.

    If max_norm is None or nonpositive, return x unchanged.
    """
    x = np.asarray(x, dtype=float)

    if max_norm is None or max_norm <= 0.0:
        return x

    norm = float(np.linalg.norm(x))

    if norm <= max_norm or norm < 1e-12:
        return x

    return x * (max_norm / norm)


def inverse_se3(T: np.ndarray) -> np.ndarray:
    """Inverse of an SE(3) matrix.

    T has block form:

        T = [ R  p ]
            [ 0  1 ]

    The inverse is:

        T^{-1} = [ R^T  -R^T p ]
                 [  0      1    ]
    """
    T = np.asarray(T, dtype=float).reshape(4, 4)

    R = T[:3, :3]
    p = T[:3, 3]

    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ p

    return T_inv


def adjoint_se3(T: np.ndarray) -> np.ndarray:
    """Group adjoint matrix for SE(3).

    Convention:
        xi = [omega, v]

    and

        xi^ = Tdot T^{-1}.

    For

        T = [ R  p ]
            [ 0  1 ],

    the adjoint is

        Ad_T = [ R        0 ]
               [ [p]R     R ]

    where [p] is the skew matrix such that [p]x = p cross x.
    """
    T = np.asarray(T, dtype=float).reshape(4, 4)

    R = T[:3, :3]
    p = T[:3, 3]

    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[3:, :3] = skew(p) @ R
    Ad[3:, 3:] = R

    return Ad


def rotation_6d(R: np.ndarray) -> np.ndarray:
    """Continuous 6D representation of a rotation matrix.

    We use the first two columns of R, stacked column-wise:

        [R[:, 0], R[:, 1]]
    """
    R = np.asarray(R, dtype=float).reshape(3, 3)
    return R[:, :2].reshape(6, order="F")

def so3_exp(phi: np.ndarray) -> np.ndarray:
    """Exponential map R^3 -> SO(3) (Rodrigues' formula).

    ``phi`` is a rotation vector; ``||phi||`` is the rotation angle in radians
    and ``phi/||phi||`` the axis. Inverse of :func:`so3_log`.
    """
    phi = np.asarray(phi, dtype=float).reshape(3)
    theta = float(np.linalg.norm(phi))

    if theta < 1e-9:
        return np.eye(3)

    k = phi / theta
    K = skew(k)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> R^3.

    Returns a rotation vector phi such that:

        ||phi|| = rotation angle in radians.
    """
    R = np.asarray(R, dtype=float).reshape(3, 3)

    cos_theta = 0.5 * (np.trace(R) - 1.0)
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))

    theta = float(np.arccos(cos_theta))

    if theta < 1e-8:
        return vee(0.5 * (R - R.T))

    if np.pi - theta < 1e-5:
        # Rare fallback near 180 degrees; almost never triggered by the smooth
        # tracking trajectories here.
        A = 0.5 * (R + np.eye(3))
        i = int(np.argmax(np.diag(A)))

        axis = np.zeros(3)
        axis[i] = np.sqrt(max(A[i, i], 0.0))

        if axis[i] > 1e-8:
            j = (i + 1) % 3
            k = (i + 2) % 3
            axis[j] = A[i, j] / axis[i]
            axis[k] = A[i, k] / axis[i]
        else:
            axis[0] = 1.0

        axis_norm = np.linalg.norm(axis)
        if axis_norm > 1e-12:
            axis = axis / axis_norm

        return theta * axis

    return vee((theta / (2.0 * np.sin(theta))) * (R - R.T))