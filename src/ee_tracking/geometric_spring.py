from __future__ import annotations

import numpy as np

from ee_tracking.maths import as_row, asym, skew, vee


def spring_wrench_e(
    T_ev: np.ndarray,
    Go: np.ndarray,
    Gt: np.ndarray,
    Gc: np.ndarray,
) -> np.ndarray:
    """Compute geometric spring wrench covector expressed in frame e.

    Convention
    ----------
    T_ev is the current end-effector frame e relative to the virtual/target
    frame v.

    It maps e-coordinates to v-coordinates.

    The formula uses:
        R_e^v, p_e^v from T_ev
        R_v^e = (R_e^v)^T

    Output
    ------
    W_e:
        row covector with shape (1, 6), ordered as

            W_e = [m_e, f_e]

        dual to

            xi_e = [omega_e, v_e].
    """
    T_ev = np.asarray(T_ev, dtype=float).reshape(4, 4)

    R_e_v = T_ev[:3, :3]
    p_e_v = T_ev[:3, 3]

    R_v_e = R_e_v.T
    p_hat = skew(p_e_v)

    Go = np.asarray(Go, dtype=float).reshape(3, 3)
    Gt = np.asarray(Gt, dtype=float).reshape(3, 3)
    Gc = np.asarray(Gc, dtype=float).reshape(3, 3)

    # Formula:
    #
    # m~^e =
    #   -2 as(Go R_e^v)
    #   - as(Gt R_v^e p~ p~ R_e^v)
    #   - 2 as(Gc p~ R_e^v)
    #
    # f~^e =
    #   - R_v^e as(Gt p~) R_e^v
    #   - as(Gt R_v^e p~ R_e^v)
    #   - 2 as(Gc R_e^v)
    #
    # Here asym(A) returns the skew-symmetric part of A.
    m_hat = (
        -2.0 * asym(Go @ R_e_v)
        - asym(Gt @ R_v_e @ p_hat @ p_hat @ R_e_v)
        - 2.0 * asym(Gc @ p_hat @ R_e_v)
    )

    f_hat = (
        -R_v_e @ asym(Gt @ p_hat) @ R_e_v
        - asym(Gt @ R_v_e @ p_hat @ R_e_v)
        - 2.0 * asym(Gc @ R_e_v)
    )

    m_e = vee(m_hat)
    f_e = vee(f_hat)

    return as_row(np.concatenate([m_e, f_e]), width=6)


def diagonal_costiffness(
    k_rot: float,
    k_trans: float,
    k_coupling: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simple diagonal co-stiffness matrices for first experiments.

    The factors 1/2 are convenient because the formula contains factors of 2.
    """
    Go = 0.5 * k_rot * np.eye(3)
    Gt = 0.5 * k_trans * np.eye(3)
    Gc = 0.5 * k_coupling * np.eye(3)

    return Go, Gt, Gc