"""Core episode rollout for evaluation.

A single, reusable rollout that records the per-step time series needed for
every downstream metric, table, plot and video. It is policy-agnostic: pass
``model=None`` to roll out the nominal (zero-residual) controller, or a loaded
SAC model to roll out the learned residual. An optional ``trajectory_factory``
injects an arbitrary target trajectory (e.g. a rotating SE(3) target) in place
of the one the env would sample, so the suites can build custom scenarios
without touching the env.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ee_tracking.mujoco_kinematics import site_transform_ew
from ee_tracking.tracking_env import ResidualTrackingConfig, ResidualTrackingEnv


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_MODEL_XML = (
    PROJECT_ROOT
    / "third_party"
    / "mujoco_menagerie"
    / "universal_robots_ur5e"
    / "scene_torque.xml"
)

# A residual axis counts as saturated when |action_i| reaches the box edge.
SATURATION_THRESHOLD = 0.99

# Factory: given the env *after* reset (so it can read the home pose via
# ``site_transform_ew(env.data, env.site_id)``), return a trajectory object
# exposing ``evaluate(t)`` / ``acceleration(t)`` like the built-in trajectories.
TrajectoryFactory = Callable[[ResidualTrackingEnv], object]


@dataclass
class EpisodeTrace:
    """Per-step time series of one rolled-out episode.

    Arrays are shape ``(T,)`` unless noted; ``action`` is ``(T, 6)`` and the
    position arrays are ``(T, 3)`` in the world frame.
    """

    label: str            # "nominal" or "residual"
    seed: int
    delay_steps: int
    control_dt: float

    t: np.ndarray
    pos_error: np.ndarray          # m
    rot_log_norm: np.ndarray       # rad (geodesic orientation error)
    rot_cost: np.ndarray           # rad^2
    reward: np.ndarray
    tau_norm: np.ndarray
    tau_limit_norm: np.ndarray
    joint_limit_cost: np.ndarray

    action: np.ndarray             # (T, 6) in [-1, 1]
    w_rl_norm: np.ndarray
    residual_force_norm: np.ndarray
    residual_moment_norm: np.ndarray

    tau_applied: np.ndarray        # (T, nu) applied actuator command (post-clip joint torque)
    actuator_clipped: np.ndarray   # (T,) bool: any actuator at its torque limit this step
    qacc: np.ndarray               # (T, nv) joint acceleration

    ee_pos: np.ndarray             # (T, 3) world
    target_pos: np.ndarray         # (T, 3) world

    @property
    def n_steps(self) -> int:
        return int(self.t.shape[0])


def make_env(
    config: ResidualTrackingConfig,
    model_xml: Path | str = DEFAULT_MODEL_XML,
) -> ResidualTrackingEnv:
    """Construct a tracking env for evaluation (no vectorization)."""
    return ResidualTrackingEnv(model_xml=Path(model_xml), config=config)


def _ee_position(env: ResidualTrackingEnv) -> np.ndarray:
    return site_transform_ew(env.data, env.site_id)[:3, 3].copy()


def _target_position(env: ResidualTrackingEnv, t: float) -> np.ndarray:
    T_vw, _, _ = env.trajectory.evaluate(t)
    return T_vw[:3, 3].copy()


def rollout_episode(
    env: ResidualTrackingEnv,
    *,
    model=None,
    seed: int = 0,
    trajectory_factory: Optional[TrajectoryFactory] = None,
    deterministic: bool = True,
) -> EpisodeTrace:
    """Roll out one episode and return its :class:`EpisodeTrace`.

    ``model=None`` rolls out the nominal controller (zero residual). When
    ``trajectory_factory`` is given, it replaces the env's sampled trajectory
    right after reset, and the first observation is recomputed so the policy
    sees the injected target from step 0.
    """
    obs, _ = env.reset(seed=seed)

    if trajectory_factory is not None:
        env.trajectory = trajectory_factory(env)
        obs, _ = env._make_observation()

    label = "nominal" if model is None else "residual"
    zero_action = np.zeros(env.action_space.shape, dtype=np.float32)

    t = []
    pos_error = []
    rot_log_norm = []
    rot_cost = []
    reward_list = []
    tau_norm = []
    tau_limit_norm = []
    joint_limit_cost = []
    actions = []
    w_rl_norm = []
    residual_force_norm = []
    residual_moment_norm = []
    tau_applied = []
    actuator_clipped = []
    qacc = []
    ee_pos = []
    target_pos = []

    # Actuator torque limits (the env clips data.ctrl to this range), used to
    # flag a step as saturated when any actuator sits at its bound.
    ctrl_low = np.asarray(env._ctrl_low, dtype=float)
    ctrl_high = np.asarray(env._ctrl_high, dtype=float)

    while True:
        if model is None:
            action = zero_action
        else:
            action, _ = model.predict(obs, deterministic=deterministic)

        obs, reward, terminated, truncated, info = env.step(action)

        now = float(info["t"])
        t.append(now)
        pos_error.append(float(info["pos_error"]))
        rot_log_norm.append(float(info["rot_log_norm"]))
        rot_cost.append(float(info["rot_cost"]))
        reward_list.append(float(reward))
        tau_norm.append(float(info["tau_norm"]))
        tau_limit_norm.append(float(info["tau_limit_norm"]))
        joint_limit_cost.append(float(info["joint_limit_cost"]))
        actions.append(np.asarray(action, dtype=float).reshape(6).copy())
        w_rl_norm.append(float(info["W_rl_norm"]))
        residual_force_norm.append(float(info["residual_force_norm"]))
        residual_moment_norm.append(float(info["residual_moment_norm"]))

        ctrl = np.asarray(env.data.ctrl, dtype=float).copy()
        tau_applied.append(ctrl)
        actuator_clipped.append(
            bool(np.any(np.isclose(ctrl, ctrl_high) | np.isclose(ctrl, ctrl_low)))
        )
        qacc.append(np.asarray(env.data.qacc, dtype=float).copy())

        ee_pos.append(_ee_position(env))
        target_pos.append(_target_position(env, now))

        if terminated or truncated:
            break

    return EpisodeTrace(
        label=label,
        seed=seed,
        delay_steps=int(env._delay_steps),
        control_dt=float(env.control_dt),
        t=np.asarray(t, dtype=float),
        pos_error=np.asarray(pos_error, dtype=float),
        rot_log_norm=np.asarray(rot_log_norm, dtype=float),
        rot_cost=np.asarray(rot_cost, dtype=float),
        reward=np.asarray(reward_list, dtype=float),
        tau_norm=np.asarray(tau_norm, dtype=float),
        tau_limit_norm=np.asarray(tau_limit_norm, dtype=float),
        joint_limit_cost=np.asarray(joint_limit_cost, dtype=float),
        action=np.asarray(actions, dtype=float),
        w_rl_norm=np.asarray(w_rl_norm, dtype=float),
        residual_force_norm=np.asarray(residual_force_norm, dtype=float),
        residual_moment_norm=np.asarray(residual_moment_norm, dtype=float),
        tau_applied=np.asarray(tau_applied, dtype=float),
        actuator_clipped=np.asarray(actuator_clipped, dtype=bool),
        qacc=np.asarray(qacc, dtype=float),
        ee_pos=np.asarray(ee_pos, dtype=float),
        target_pos=np.asarray(target_pos, dtype=float),
    )
