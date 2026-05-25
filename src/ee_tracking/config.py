from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import shutil

import numpy as np
import yaml

from ee_tracking.tracking_env import ResidualTrackingConfig


@dataclass(frozen=True)
class SacTrainingConfig:
    seed: int = 0
    total_timesteps: int = 100_000

    learning_rate: float = 3e-4
    buffer_size: int = 300_000
    learning_starts: int = 5_000
    batch_size: int = 256

    gamma: float = 0.98
    tau: float = 0.005

    train_freq: int = 1
    gradient_steps: int = 1

    eval_freq: int = 5_000
    n_eval_episodes: int = 1
    checkpoint_freq: int = 20_000

    device: str = "cpu"


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in {path}")

    return data


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    section = data.get(name, {})

    if section is None:
        return {}

    if not isinstance(section, dict):
        raise ValueError(f"YAML section {name!r} must be a mapping.")

    return section


def _array(value: Any, default: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if value is None:
        arr = np.asarray(default, dtype=float)
    else:
        arr = np.asarray(value, dtype=float)

    if arr.shape != shape:
        raise ValueError(f"Expected array shape {shape}, got {arr.shape}")

    return arr


def make_tracking_config(data: dict[str, Any]) -> ResidualTrackingConfig:
    defaults = ResidualTrackingConfig()

    model = _section(data, "model")
    robot = _section(data, "robot")
    trajectory = _section(data, "trajectory")
    controller = _section(data, "controller")
    residual = _section(data, "residual")
    observation = _section(data, "observation")
    reward = _section(data, "reward")
    randomisation = _section(data, "trajectory_randomisation")
    control_delay = _section(data, "control_delay")

    return ResidualTrackingConfig(
        q_home=_array(
            robot.get("q_home"),
            defaults.q_home,
            shape=(6,),
        ),
        ee_site_name=str(
            model.get("ee_site_name", defaults.ee_site_name)
        ),
        trajectory_type=str(
            trajectory.get("trajectory_type", defaults.trajectory_type)
        ),
        control_dt=float(
            trajectory.get("control_dt", defaults.control_dt)
        ),
        episode_duration=float(
            trajectory.get("episode_duration", defaults.episode_duration)
        ),
        circle_radius=float(
            trajectory.get("circle_radius", defaults.circle_radius)
        ),
        circle_period=float(
            trajectory.get("circle_period", defaults.circle_period)
        ),
        circle_plane=str(
            trajectory.get("circle_plane", defaults.circle_plane)
        ),
        target_base_offset_world=_array(
            trajectory.get("target_base_offset_world"),
            defaults.target_base_offset_world,
            shape=(3,),
        ),
        target_rotation_offset=_array(
            trajectory.get("target_rotation_offset"),
            defaults.target_rotation_offset,
            shape=(3, 3),
        ),
        k_trans=float(
            controller.get("k_trans", defaults.k_trans)
        ),
        k_rot=float(
            controller.get("k_rot", defaults.k_rot)
        ),
        k_coupling=float(
            controller.get("k_coupling", defaults.k_coupling)
        ),
        d_trans=float(
            controller.get("d_trans", defaults.d_trans)
        ),
        d_rot=float(
            controller.get("d_rot", defaults.d_rot)
        ),
        joint_damping=_array(
            controller.get("joint_damping"),
            defaults.joint_damping,
            shape=(6,),
        ),
        max_mu=float(
            controller.get("max_mu", defaults.max_mu)
        ),
        max_phi=float(
            controller.get("max_phi", defaults.max_phi)
        ),
        joint_limit_safety=bool(
            controller.get("joint_limit_safety", defaults.joint_limit_safety)
        ),
        joint_limit_rho=float(
            controller.get("joint_limit_rho", defaults.joint_limit_rho)
        ),
        joint_limit_k_rep=float(
            controller.get("joint_limit_k_rep", defaults.joint_limit_k_rep)
        ),
        joint_limit_k_damp=float(
            controller.get("joint_limit_k_damp", defaults.joint_limit_k_damp)
        ),
        residual_mu_scale=float(
            residual.get("residual_mu_scale", defaults.residual_mu_scale)
        ),
        residual_phi_scale=float(
            residual.get("residual_phi_scale", defaults.residual_phi_scale)
        ),
        preview_steps=int(
            observation.get("preview_steps", defaults.preview_steps)
        ),
        preview_dt=float(
            observation.get("preview_dt", defaults.preview_dt)
        ),
        include_phase=bool(
            observation.get("include_phase", defaults.include_phase)
        ),
        include_target_accel=bool(
            observation.get("include_target_accel", defaults.include_target_accel)
        ),
        include_orientation_preview=bool(
            observation.get("include_orientation_preview", defaults.include_orientation_preview)
        ),
        include_target_omega=bool(
            observation.get("include_target_omega", defaults.include_target_omega)
        ),
        accel_scale=float(
            observation.get("accel_scale", defaults.accel_scale)
        ),
        q_scale=float(
            observation.get("q_scale", defaults.q_scale)
        ),
        qvel_scale=float(
            observation.get("qvel_scale", defaults.qvel_scale)
        ),
        position_scale=float(
            observation.get("position_scale", defaults.position_scale)
        ),
        omega_scale=float(
            observation.get("omega_scale", defaults.omega_scale)
        ),
        linear_twist_scale=float(
            observation.get("linear_twist_scale", defaults.linear_twist_scale)
        ),
        reward_position=float(
            reward.get("reward_position", defaults.reward_position)
        ),
        reward_rotation=float(
            reward.get("reward_rotation", defaults.reward_rotation)
        ),
        reward_twist=float(
            reward.get("reward_twist", defaults.reward_twist)
        ),
        reward_action=float(
            reward.get("reward_action", defaults.reward_action)
        ),
        reward_delta_action=float(
            reward.get("reward_delta_action", defaults.reward_delta_action)
        ),
        reward_tau_rl=float(
            reward.get("reward_tau_rl", defaults.reward_tau_rl)
        ),
        reward_positive_power_rl=float(
            reward.get(
                "reward_positive_power_rl",
                defaults.reward_positive_power_rl,
            )
        ),
        reward_position_cap=float(
            reward.get("reward_position_cap", defaults.reward_position_cap)
        ),
        reward_joint_limit=float(
            reward.get("reward_joint_limit", defaults.reward_joint_limit)
        ),
        joint_limit_cost_onset=float(
            reward.get("joint_limit_cost_onset", defaults.joint_limit_cost_onset)
        ),
        joint_limit_cost_width=float(
            reward.get("joint_limit_cost_width", defaults.joint_limit_cost_width)
        ),
                randomise_circle=bool(
            randomisation.get("randomise_circle", defaults.randomise_circle)
        ),
        circle_radius_min=float(
            randomisation.get("circle_radius_min", defaults.circle_radius_min)
        ),
        circle_radius_max=float(
            randomisation.get("circle_radius_max", defaults.circle_radius_max)
        ),
        circle_speed_min=float(
            randomisation.get("circle_speed_min", defaults.circle_speed_min)
        ),
        circle_speed_max=float(
            randomisation.get("circle_speed_max", defaults.circle_speed_max)
        ),
        circle_plane_choices=tuple(
            randomisation.get(
                "circle_plane_choices",
                list(defaults.circle_plane_choices),
            )
        ),
        randomise_circle_phase=bool(
            randomisation.get(
                "randomise_circle_phase",
                defaults.randomise_circle_phase,
            )
        ),
        trajectory_type_choices=tuple(
            randomisation.get(
                "trajectory_type_choices",
                list(defaults.trajectory_type_choices),
            )
        ),
        figure_eight_size_scale=float(
            randomisation.get(
                "figure_eight_size_scale",
                defaults.figure_eight_size_scale,
            )
        ),
        randomise_orientation=bool(
            randomisation.get("randomise_orientation", defaults.randomise_orientation)
        ),
        orientation_amp_min=float(
            randomisation.get("orientation_amp_min", defaults.orientation_amp_min)
        ),
        orientation_amp_max=float(
            randomisation.get("orientation_amp_max", defaults.orientation_amp_max)
        ),
        orientation_period_min=float(
            randomisation.get("orientation_period_min", defaults.orientation_period_min)
        ),
        orientation_period_max=float(
            randomisation.get("orientation_period_max", defaults.orientation_period_max)
        ),
        unreachable_fraction=float(
            randomisation.get("unreachable_fraction", defaults.unreachable_fraction)
        ),
        unreachable_radius_min=float(
            randomisation.get("unreachable_radius_min", defaults.unreachable_radius_min)
        ),
        unreachable_radius_max=float(
            randomisation.get("unreachable_radius_max", defaults.unreachable_radius_max)
        ),
        floor_clearance=float(
            randomisation.get("floor_clearance", defaults.floor_clearance)
        ),
        control_delay_min_steps=int(
            control_delay.get("min_steps", defaults.control_delay_min_steps)
        ),
        control_delay_max_steps=int(
            control_delay.get("max_steps", defaults.control_delay_max_steps)
        ),
        delay_obs_steps=int(
            control_delay.get("obs_steps", defaults.delay_obs_steps)
        ),
    )


def make_training_config(data: dict[str, Any]) -> SacTrainingConfig:
    training = _section(data, "training")
    defaults = SacTrainingConfig()

    return SacTrainingConfig(
        seed=int(training.get("seed", defaults.seed)),
        total_timesteps=int(
            training.get("total_timesteps", defaults.total_timesteps)
        ),
        learning_rate=float(
            training.get("learning_rate", defaults.learning_rate)
        ),
        buffer_size=int(
            training.get("buffer_size", defaults.buffer_size)
        ),
        learning_starts=int(
            training.get("learning_starts", defaults.learning_starts)
        ),
        batch_size=int(
            training.get("batch_size", defaults.batch_size)
        ),
        gamma=float(
            training.get("gamma", defaults.gamma)
        ),
        tau=float(
            training.get("tau", defaults.tau)
        ),
        train_freq=int(
            training.get("train_freq", defaults.train_freq)
        ),
        gradient_steps=int(
            training.get("gradient_steps", defaults.gradient_steps)
        ),
        eval_freq=int(
            training.get("eval_freq", defaults.eval_freq)
        ),
        n_eval_episodes=int(
            training.get("n_eval_episodes", defaults.n_eval_episodes)
        ),
        checkpoint_freq=int(
            training.get("checkpoint_freq", defaults.checkpoint_freq)
        ),
        device=str(
            training.get("device", defaults.device)
        ),
    )


def load_experiment_config(
    path: str | Path,
) -> tuple[dict[str, Any], ResidualTrackingConfig, SacTrainingConfig]:
    raw = load_yaml_config(path)
    tracking_config = make_tracking_config(raw)
    training_config = make_training_config(raw)

    return raw, tracking_config, training_config


def copy_config_to_run_dir(config_path: str | Path, run_dir: str | Path) -> Path:
    config_path = Path(config_path)
    run_dir = Path(run_dir)

    destination = run_dir / "config.yaml"
    shutil.copy2(config_path, destination)

    return destination