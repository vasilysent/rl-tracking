from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from ee_tracking.config import load_experiment_config
from ee_tracking.tracking_env import ResidualTrackingConfig, ResidualTrackingEnv


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_XML = (
    PROJECT_ROOT
    / "third_party"
    / "mujoco_menagerie"
    / "universal_robots_ur5e"
    / "scene_torque.xml"
)

RUN_DIR = (
    PROJECT_ROOT
    / "runs"
    / "sac_residual"
    / "20260522_175813"
)

POLICY_KIND = "best"
# POLICY_KIND = "final"

SEED = 100

N_RANDOM_EPISODES = 30

OUTPUT_CSV = RUN_DIR / f"generalisation_{POLICY_KIND}.csv"


def policy_path(run_dir: Path, policy_kind: str) -> Path:
    if policy_kind == "final":
        return run_dir / "final_model.zip"

    if policy_kind == "best":
        return run_dir / "best_model" / "best_model.zip"

    raise ValueError(f"Unknown policy kind: {policy_kind!r}")


def trajectory_summary(env: ResidualTrackingEnv) -> dict:
    if env.trajectory is None:
        return {
            "sampled_radius": np.nan,
            "sampled_period": np.nan,
            "sampled_plane": "",
        }

    # CircleTrajectory exposes ``radius``; FigureEightTrajectory exposes ``size``.
    size = getattr(env.trajectory, "radius", getattr(env.trajectory, "size", np.nan))
    return {
        "sampled_radius": float(size),
        "sampled_period": float(env.trajectory.period),
        "sampled_plane": str(env.trajectory.plane),
    }


def run_zero_action_episode(env: ResidualTrackingEnv, seed: int) -> dict:
    obs, info = env.reset(seed=seed)

    traj = trajectory_summary(env)

    rewards = []
    pos_errors = []
    rot_costs = []
    tau_norms = []

    action = np.zeros(env.action_space.shape, dtype=np.float32)

    while True:
        obs, reward, terminated, truncated, info = env.step(action)

        rewards.append(float(reward))
        pos_errors.append(float(info["pos_error"]))
        rot_costs.append(float(info["rot_cost"]))
        tau_norms.append(float(info["tau_norm"]))

        if terminated or truncated:
            break

    return {
        "return": float(np.sum(rewards)),
        "mean_reward": float(np.mean(rewards)),
        "mean_pos_error": float(np.mean(pos_errors)),
        "max_pos_error": float(np.max(pos_errors)),
        "mean_rot_cost": float(np.mean(rot_costs)),
        "max_rot_cost": float(np.max(rot_costs)),
        "mean_tau_norm": float(np.mean(tau_norms)),
        **traj,
    }


def run_policy_episode(
    env: ResidualTrackingEnv,
    model: SAC,
    seed: int,
) -> dict:
    obs, info = env.reset(seed=seed)

    traj = trajectory_summary(env)

    rewards = []
    pos_errors = []
    rot_costs = []
    tau_norms = []
    action_norms = []
    w_rl_norms = []

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        rewards.append(float(reward))
        pos_errors.append(float(info["pos_error"]))
        rot_costs.append(float(info["rot_cost"]))
        tau_norms.append(float(info["tau_norm"]))
        action_norms.append(float(np.linalg.norm(action)))
        w_rl_norms.append(float(info["W_rl_norm"]))

        if terminated or truncated:
            break

    return {
        "return": float(np.sum(rewards)),
        "mean_reward": float(np.mean(rewards)),
        "mean_pos_error": float(np.mean(pos_errors)),
        "max_pos_error": float(np.max(pos_errors)),
        "mean_rot_cost": float(np.mean(rot_costs)),
        "max_rot_cost": float(np.max(rot_costs)),
        "mean_tau_norm": float(np.mean(tau_norms)),
        "mean_action_norm": float(np.mean(action_norms)),
        "mean_W_rl_norm": float(np.mean(w_rl_norms)),
        **traj,
    }


def make_deterministic_test_configs(
    base: ResidualTrackingConfig,
    trajectory_type: str = "circle",
) -> list[tuple[str, ResidualTrackingConfig]]:
    # Fix the trajectory shape and remove control delay so this study isolates
    # trajectory generalisation (the delay range, if any, is tested separately
    # by evaluate_delay_robustness.py). obs_steps is left untouched so a
    # delay-aware policy keeps its observation size.
    base = replace(
        base,
        randomise_circle=False,
        randomise_orientation=False,
        control_delay_min_steps=0,
        control_delay_max_steps=0,
        trajectory_type=trajectory_type,
        trajectory_type_choices=(),
    )

    configs = []

    base_radius = base.circle_radius
    base_period = base.circle_period

    configs.append(("train_config", base))

    for radius_scale in [0.7, 0.85, 1.15, 1.3]:
        configs.append(
            (
                f"radius_x{radius_scale:.2f}",
                replace(
                    base,
                    circle_radius=radius_scale * base_radius,
                    circle_period=base_period,
                    circle_plane="yz",
                ),
            )
        )

    for period_scale in [0.75, 0.9, 1.1, 1.25]:
        configs.append(
            (
                f"period_x{period_scale:.2f}",
                replace(
                    base,
                    circle_radius=base_radius,
                    circle_period=period_scale * base_period,
                    circle_plane="yz",
                ),
            )
        )

    configs.append(
        (
            "larger_faster",
            replace(
                base,
                circle_radius=1.2 * base_radius,
                circle_period=0.85 * base_period,
                circle_plane="yz",
            ),
        )
    )

    configs.append(
        (
            "larger_slower",
            replace(
                base,
                circle_radius=1.2 * base_radius,
                circle_period=1.2 * base_period,
                circle_plane="yz",
            ),
        )
    )

    for plane in ["xy", "xz"]:
        configs.append(
            (
                f"plane_{plane}",
                replace(
                    base,
                    circle_radius=base_radius,
                    circle_period=base_period,
                    circle_plane=plane,
                ),
            )
        )

    return configs


def evaluate_case(
    name: str,
    config: ResidualTrackingConfig,
    model: SAC,
    seed: int,
) -> dict:
    env_zero = ResidualTrackingEnv(
        model_xml=MODEL_XML,
        config=config,
    )

    env_policy = ResidualTrackingEnv(
        model_xml=MODEL_XML,
        config=config,
    )

    zero = run_zero_action_episode(env_zero, seed=seed)
    policy = run_policy_episode(env_policy, model=model, seed=seed)

    zero_error = zero["mean_pos_error"]
    policy_error = policy["mean_pos_error"]

    improvement = 100.0 * (zero_error - policy_error) / max(zero_error, 1e-12)

    return {
        "section": "deterministic_grid",
        "case": name,
        "radius": config.circle_radius,
        "period": config.circle_period,
        "plane": config.circle_plane,
        "randomise_circle": bool(config.randomise_circle),
        "zero_return": zero["return"],
        "policy_return": policy["return"],
        "zero_mean_pos_error": zero["mean_pos_error"],
        "policy_mean_pos_error": policy["mean_pos_error"],
        "zero_max_pos_error": zero["max_pos_error"],
        "policy_max_pos_error": policy["max_pos_error"],
        "zero_mean_rot_cost": zero["mean_rot_cost"],
        "policy_mean_rot_cost": policy["mean_rot_cost"],
        "zero_max_rot_cost": zero["max_rot_cost"],
        "policy_max_rot_cost": policy["max_rot_cost"],
        "zero_mean_tau_norm": zero["mean_tau_norm"],
        "policy_mean_tau_norm": policy["mean_tau_norm"],
        "policy_mean_action_norm": policy["mean_action_norm"],
        "policy_mean_W_rl_norm": policy["mean_W_rl_norm"],
        "position_improvement_percent": improvement,
    }


def print_deterministic_row(row: dict) -> None:
    print(
        f"{row['case']:16s}  "
        f"r={row['radius']:.3f}  "
        f"T={row['period']:.3f}  "
        f"plane={row['plane']:2s}  "
        f"zero={100.0 * row['zero_mean_pos_error']:6.2f} cm  "
        f"policy={100.0 * row['policy_mean_pos_error']:6.2f} cm  "
        f"impr={row['position_improvement_percent']:7.2f}%  "
        f"rot={row['policy_mean_rot_cost']:.4f}  "
        f"|a|={row['policy_mean_action_norm']:.3f}"
    )


def aggregate(values: list[float]) -> tuple[float, float, float]:
    x = np.array(values, dtype=float)
    return float(np.mean(x)), float(np.std(x)), float(np.max(x))


def evaluate_randomised_distribution(
    config: ResidualTrackingConfig,
    model: SAC,
    n_episodes: int,
    seed0: int,
) -> dict:
    env_zero = ResidualTrackingEnv(
        model_xml=MODEL_XML,
        config=config,
    )

    env_policy = ResidualTrackingEnv(
        model_xml=MODEL_XML,
        config=config,
    )

    zero_results = []
    policy_results = []

    for episode in range(n_episodes):
        seed = seed0 + episode

        zero_results.append(
            run_zero_action_episode(
                env=env_zero,
                seed=seed,
            )
        )

        policy_results.append(
            run_policy_episode(
                env=env_policy,
                model=model,
                seed=seed,
            )
        )

    zero_mean_errors = [r["mean_pos_error"] for r in zero_results]
    policy_mean_errors = [r["mean_pos_error"] for r in policy_results]

    zero_mean_rot_costs = [r["mean_rot_cost"] for r in zero_results]
    policy_mean_rot_costs = [r["mean_rot_cost"] for r in policy_results]

    policy_action_norms = [r["mean_action_norm"] for r in policy_results]
    policy_w_rl_norms = [r["mean_W_rl_norm"] for r in policy_results]

    sampled_radii = [r["sampled_radius"] for r in policy_results]
    sampled_periods = [r["sampled_period"] for r in policy_results]

    zero_err_mean, zero_err_std, zero_err_max = aggregate(zero_mean_errors)
    policy_err_mean, policy_err_std, policy_err_max = aggregate(policy_mean_errors)

    zero_rot_mean, zero_rot_std, zero_rot_max = aggregate(zero_mean_rot_costs)
    policy_rot_mean, policy_rot_std, policy_rot_max = aggregate(policy_mean_rot_costs)

    action_mean, action_std, action_max = aggregate(policy_action_norms)
    w_rl_mean, w_rl_std, w_rl_max = aggregate(policy_w_rl_norms)

    radius_mean, radius_std, radius_max = aggregate(sampled_radii)
    period_mean, period_std, period_max = aggregate(sampled_periods)

    improvement = 100.0 * (zero_err_mean - policy_err_mean) / max(zero_err_mean, 1e-12)

    return {
        "section": "randomised_distribution",
        "case": "randomised_config",
        "radius": config.circle_radius,
        "period": config.circle_period,
        "plane": config.circle_plane,
        "randomise_circle": bool(config.randomise_circle),
        "n_episodes": n_episodes,
        "sampled_radius_mean": radius_mean,
        "sampled_radius_std": radius_std,
        "sampled_radius_max": radius_max,
        "sampled_period_mean": period_mean,
        "sampled_period_std": period_std,
        "sampled_period_max": period_max,
        "zero_mean_pos_error": zero_err_mean,
        "zero_std_pos_error": zero_err_std,
        "zero_max_mean_pos_error": zero_err_max,
        "policy_mean_pos_error": policy_err_mean,
        "policy_std_pos_error": policy_err_std,
        "policy_max_mean_pos_error": policy_err_max,
        "zero_mean_rot_cost": zero_rot_mean,
        "zero_std_rot_cost": zero_rot_std,
        "zero_max_mean_rot_cost": zero_rot_max,
        "policy_mean_rot_cost": policy_rot_mean,
        "policy_std_rot_cost": policy_rot_std,
        "policy_max_mean_rot_cost": policy_rot_max,
        "policy_mean_action_norm": action_mean,
        "policy_std_action_norm": action_std,
        "policy_max_action_norm": action_max,
        "policy_mean_W_rl_norm": w_rl_mean,
        "policy_std_W_rl_norm": w_rl_std,
        "policy_max_W_rl_norm": w_rl_max,
        "position_improvement_percent": improvement,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = sorted({key for row in rows for key in row.keys()})

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trajectory generalisation evaluation.")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--policy-kind", choices=["best", "final"], default=POLICY_KIND)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--trajectory-type",
        choices=["circle", "figure_eight"],
        default="circle",
        help="Trajectory shape to evaluate generalisation on.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    run_dir: Path = args.run_dir.resolve()
    policy_kind = args.policy_kind
    seed = args.seed
    trajectory_type = args.trajectory_type

    config_path = run_dir / "config.yaml"
    model_path = policy_path(run_dir, policy_kind)
    output_csv = run_dir / f"generalisation_{policy_kind}_{trajectory_type}.csv"

    if not config_path.exists():
        raise FileNotFoundError(f"Could not find run config: {config_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Could not find policy: {model_path}")

    raw_config, base_tracking_config, training_config = load_experiment_config(config_path)

    model = SAC.load(
        str(model_path),
        device=training_config.device,
    )

    rows = []

    print("Generalisation evaluation")
    print("=========================")
    print("run:", run_dir)
    print("policy:", model_path)
    print("config:", config_path)
    print("shape:", trajectory_type)
    print()

    print("Deterministic grid")
    print("------------------")
    print(
        f"{'case':16s}  "
        f"{'radius':>7s}  "
        f"{'period':>7s}  "
        f"{'pl':>5s}  "
        f"{'zero':>11s}  "
        f"{'policy':>12s}  "
        f"{'impr':>11s}  "
        f"{'rot':>9s}  "
        f"{'|a|':>7s}"
    )
    print("-" * 110)

    deterministic_configs = make_deterministic_test_configs(
        base_tracking_config,
        trajectory_type=trajectory_type,
    )

    for index, (name, config) in enumerate(deterministic_configs):
        row = evaluate_case(
            name=name,
            config=config,
            model=model,
            seed=seed + index,
        )

        rows.append(row)
        print_deterministic_row(row)

    print()
    print("Randomised distribution")
    print("-----------------------")

    random_config = replace(
        base_tracking_config,
        randomise_orientation=False,
        control_delay_min_steps=0,
        control_delay_max_steps=0,
        trajectory_type=trajectory_type,
        trajectory_type_choices=(),
    )

    random_row = evaluate_randomised_distribution(
        config=random_config,
        model=model,
        n_episodes=N_RANDOM_EPISODES,
        seed0=seed + 1000,
    )

    rows.append(random_row)

    print(f"episodes: {N_RANDOM_EPISODES}")
    print(f"randomise_circle: {base_tracking_config.randomise_circle}")
    print(
        f"sampled radius: mean={random_row['sampled_radius_mean']:.4f}, "
        f"std={random_row['sampled_radius_std']:.4f}, "
        f"max={random_row['sampled_radius_max']:.4f}"
    )
    print(
        f"sampled period: mean={random_row['sampled_period_mean']:.4f}, "
        f"std={random_row['sampled_period_std']:.4f}, "
        f"max={random_row['sampled_period_max']:.4f}"
    )
    print(
        f"zero position error: "
        f"mean={100.0 * random_row['zero_mean_pos_error']:.2f} cm, "
        f"std={100.0 * random_row['zero_std_pos_error']:.2f} cm, "
        f"max={100.0 * random_row['zero_max_mean_pos_error']:.2f} cm"
    )
    print(
        f"policy position error: "
        f"mean={100.0 * random_row['policy_mean_pos_error']:.2f} cm, "
        f"std={100.0 * random_row['policy_std_pos_error']:.2f} cm, "
        f"max={100.0 * random_row['policy_max_mean_pos_error']:.2f} cm"
    )
    print(
        f"zero rot_cost: "
        f"mean={random_row['zero_mean_rot_cost']:.5f}, "
        f"std={random_row['zero_std_rot_cost']:.5f}, "
        f"max={random_row['zero_max_mean_rot_cost']:.5f}"
    )
    print(
        f"policy rot_cost: "
        f"mean={random_row['policy_mean_rot_cost']:.5f}, "
        f"std={random_row['policy_std_rot_cost']:.5f}, "
        f"max={random_row['policy_max_mean_rot_cost']:.5f}"
    )
    print(
        f"position improvement: "
        f"{random_row['position_improvement_percent']:.2f}%"
    )
    print(
        f"policy action norm: "
        f"mean={random_row['policy_mean_action_norm']:.3f}, "
        f"std={random_row['policy_std_action_norm']:.3f}, "
        f"max={random_row['policy_max_action_norm']:.3f}"
    )

    write_csv(output_csv, rows)

    print()
    print("Saved CSV:")
    print(output_csv)


if __name__ == "__main__":
    main()