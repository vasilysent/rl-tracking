from __future__ import annotations

import mujoco
import numpy as np

from ee_tracking.geometric_spring import spring_wrench_e
from ee_tracking.maths import adjoint_se3, as_row, inverse_se3
from ee_tracking.mujoco_kinematics import jacobian_se3_site, site_transform_ew


def clip_vector_norm(x: np.ndarray, max_norm: float | None) -> np.ndarray:
    """Clip a vector by Euclidean norm."""
    x = np.asarray(x, dtype=float).reshape(-1)

    if max_norm is None or max_norm <= 0.0:
        return x

    norm = float(np.linalg.norm(x))

    if norm < 1e-12 or norm <= max_norm:
        return x

    return x * (max_norm / norm)


def clip_wrench_covector(
    W: np.ndarray,
    max_mu: float | None,
    max_phi: float | None,
) -> np.ndarray:
    """Clip W = [mu, phi] blockwise.

    W is a row covector with shape (1, 6), dual to xi = [omega, v].

    max_mu clips the rotational covector part.
    max_phi clips the translational covector part.
    """
    W = as_row(W, width=6).copy()

    mu = clip_vector_norm(W[0, :3], max_mu)
    phi = clip_vector_norm(W[0, 3:], max_phi)

    return as_row(np.concatenate([mu, phi]), width=6)


def clip_actuator_ctrl(
    model: mujoco.MjModel,
    tau_row: np.ndarray,
) -> np.ndarray:
    """Clip actuator controls using MuJoCo actuator control ranges."""
    tau = as_row(tau_row, width=model.nu).reshape(-1)

    lower = model.actuator_ctrlrange[:, 0]
    upper = model.actuator_ctrlrange[:, 1]

    return as_row(np.clip(tau, lower, upper), width=model.nu)


def joint_damping_covector(
    joint_damping: np.ndarray,
    qvel: np.ndarray,
) -> np.ndarray:
    """Compute diagonal joint damping covector.

    joint_damping is a 1D array of damping coefficients:

        joint_damping = [d1, d2, ..., dn]

    The damping covector is:

        tau_damp = -[d1*qdot1, d2*qdot2, ..., dn*qdotn]
    """
    qvel = np.asarray(qvel, dtype=float).reshape(-1)
    joint_damping = np.asarray(joint_damping, dtype=float).reshape(-1)

    if joint_damping.shape != qvel.shape:
        raise ValueError(
            f"joint_damping must have shape {qvel.shape}, "
            f"got {joint_damping.shape}"
        )

    return -as_row(joint_damping * qvel, width=qvel.size)


def compute_fixed_target_spring_torque(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    T_vw: np.ndarray,
    Go: np.ndarray,
    Gt: np.ndarray,
    Gc: np.ndarray,
    D_e: np.ndarray,
    joint_damping: np.ndarray,
    max_mu: float | None = None,
    max_phi: float | None = None,
    xi_v_0: np.ndarray | None = None,
    W_rl_e: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Compute nominal + optional residual geometric spring torque.

    Conventions
    -----------
    T_ew:
        Current end-effector frame e relative to world frame w.
        Maps e-coordinates to world-coordinates.

    T_vw:
        Target/virtual frame v relative to world frame w.
        Maps v-coordinates to world-coordinates.

    T_ev:
        Current end-effector frame e relative to target frame v.

    J_0:
        World-frame se(3) Jacobian.

            xi_e^0 = J_0 qdot

    J_e:
        End-effector-frame se(3) Jacobian.

            xi_e^e = J_e qdot

    W_e:
        Row covector in the end-effector frame:

            W_e = [mu, phi]

        dual to:

            xi_e = [omega, v]

    Torque convention
    -----------------
    Row covectors:

        tau = W_e J_e

    Optional RL residual
    --------------------
    W_rl_e is an additional row covector in the end-effector frame.
    If omitted, it is zero.
    """
    if model.nu != model.nv:
        raise RuntimeError(
            "This controller assumes one direct torque actuator per DoF. "
            f"Got nu={model.nu}, nv={model.nv}."
        )

    mujoco.mj_forward(model, data)

    # -------------------------------------------------------------------------
    # Current and target configurations
    # -------------------------------------------------------------------------

    T_ew = site_transform_ew(data, site_id)
    T_we = inverse_se3(T_ew)

    T_wv = inverse_se3(T_vw)

    # T_ev maps e-coordinates to v-coordinates.
    T_ev = T_wv @ T_ew

    # -------------------------------------------------------------------------
    # Spring covector in end-effector frame
    # -------------------------------------------------------------------------

    W_e_spring = spring_wrench_e(
        T_ev=T_ev,
        Go=Go,
        Gt=Gt,
        Gc=Gc,
    )

    W_e_spring = clip_wrench_covector(
        W_e_spring,
        max_mu=max_mu,
        max_phi=max_phi,
    )

    # -------------------------------------------------------------------------
    # Jacobians and relative twist
    # -------------------------------------------------------------------------

    J_0 = jacobian_se3_site(model, data, site_id)
    J_e = adjoint_se3(T_we) @ J_0

    xi_e_0 = J_0 @ data.qvel

    if xi_v_0 is None:
        xi_v_0 = np.zeros(6)
    else:
        xi_v_0 = np.asarray(xi_v_0, dtype=float).reshape(6)

    xi_rel_e = adjoint_se3(T_we) @ (xi_e_0 - xi_v_0)

    # -------------------------------------------------------------------------
    # Damping covector in end-effector frame
    # -------------------------------------------------------------------------

    D_e = np.asarray(D_e, dtype=float).reshape(6, 6)

    W_e_damp = -as_row(xi_rel_e, width=6) @ D_e

    # -------------------------------------------------------------------------
    # Optional RL residual covector
    # -------------------------------------------------------------------------

    if W_rl_e is None:
        W_rl_e = np.zeros((1, 6), dtype=float)
    else:
        W_rl_e = as_row(W_rl_e, width=6)

    # -------------------------------------------------------------------------
    # Total task covector and torque
    # -------------------------------------------------------------------------

    W_e = W_e_spring + W_e_damp + W_rl_e

    tau_spring = W_e_spring @ J_e
    tau_damp = W_e_damp @ J_e
    tau_rl = W_rl_e @ J_e
    tau_task = W_e @ J_e

    # -------------------------------------------------------------------------
    # Bias compensation and joint damping
    # -------------------------------------------------------------------------

    tau_bias = as_row(data.qfrc_bias, width=model.nv)

    tau_joint_damp = joint_damping_covector(
        joint_damping=joint_damping,
        qvel=data.qvel,
    )

    tau_raw = tau_bias + tau_task + tau_joint_damp
    tau_cmd = clip_actuator_ctrl(model, tau_raw)

    # -------------------------------------------------------------------------
    # Diagnostics
    # -------------------------------------------------------------------------

    power_damping = float((W_e_damp @ xi_rel_e.reshape(-1, 1))[0, 0])
    power_rl = float((W_rl_e @ xi_rel_e.reshape(-1, 1))[0, 0])

    W_0_spring = W_e_spring @ adjoint_se3(T_we)
    W_0_damp = W_e_damp @ adjoint_se3(T_we)
    W_0_rl = W_rl_e @ adjoint_se3(T_we)
    W_0 = W_e @ adjoint_se3(T_we)

    info = {
        "T_ew": T_ew,
        "T_we": T_we,
        "T_vw": T_vw,
        "T_wv": T_wv,
        "T_ev": T_ev,
        "J_0": J_0,
        "J_e": J_e,
        "xi_e_0": xi_e_0,
        "xi_v_0": xi_v_0,
        "xi_rel_e": xi_rel_e,
        # Alias for the fixed-target scripts.
        "xi_e": xi_rel_e,
        "W_e_spring": W_e_spring,
        "W_e_damp": W_e_damp,
        "W_rl_e": W_rl_e,
        "W_e": W_e,
        "W_0_spring": W_0_spring,
        "W_0_damp": W_0_damp,
        "W_0_rl": W_0_rl,
        "W_0": W_0,
        "tau_spring": tau_spring,
        "tau_damp": tau_damp,
        "tau_rl": tau_rl,
        "tau_task": tau_task,
        "tau_bias": tau_bias,
        "tau_joint_damp": tau_joint_damp,
        "tau_raw": tau_raw,
        "tau_cmd": tau_cmd,
        "power_damping": power_damping,
        "power_rl": power_rl,
    }

    return tau_cmd, info