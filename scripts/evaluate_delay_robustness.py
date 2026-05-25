"""Evaluate how a trained policy and the zero-action nominal controller
degrade under unseen actuation latency.

The trajectory is held fixed (randomise_circle disabled) and the same seed is
reused for every delay, so the only variable across rows is the control delay.
Each delay reports tracking error and a jitter metric (mean second difference of
the end-effector position), which spikes once the controller starts to oscillate.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from ee_tracking.config import load_experiment_config
from ee_tracking.mujoco_kinematics import site_transform_ew
from ee_tracking.tracking_env import ResidualTrackingEnv, ResidualTrackingConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_XML = (
    PROJECT_ROOT
    / "third_party"
    / "mujoco_menagerie"
    / "universal_robots_ur5e"
    / "scene_torque.xml"
)

RUN_DIR = PROJECT_ROOT / "runs" / "sac_residual" / "20260522_175813"

POLICY_KIND = "best"

# Delay sweep, in whole control steps (control_dt seconds each).
DELAY_STEPS = [0, 1, 2, 3, 4, 5, 6, 8]

SEED = 100


def policy_path(run_dir: Path, policy_kind: str) -> Path:
    if policy_kind == "final":
        return run_dir / "final_model.zip"

    if policy_kind == "best":
        return run_dir / "best_model" / "best_model.zip"

    raise ValueError(f"Unknown policy kind: {policy_kind!r}")


def fixed_config(
    base: ResidualTrackingConfig,
    delay: int,
    trajectory_type: str,
) -> ResidualTrackingConfig:
    """Pin one trajectory shape and a deterministic delay of ``delay`` steps."""
    return replace(
        base,
        randomise_circle=False,
        randomise_orientation=False,
        control_delay_min_steps=delay,
        control_delay_max_steps=delay,
        trajectory_type=trajectory_type,
        trajectory_type_choices=(),
    )


def ee_position(env: ResidualTrackingEnv) -> np.ndarray:
    return site_transform_ew(env.data, env.site_id)[:3, 3].copy()


def smoothness_mm(positions: list[np.ndarray]) -> float:
    """Mean L2 norm of the second difference of the EE path, in millimetres.

    A still or perfectly smooth path gives ~0; oscillation/jitter inflates it.
    """
    if len(positions) < 3:
        return 0.0

    p = np.asarray(positions, dtype=float)
    second_diff = p[2:] - 2.0 * p[1:-1] + p[:-2]
    return 1000.0 * float(np.mean(np.linalg.norm(second_diff, axis=1)))


def run_episode(
    env: ResidualTrackingEnv,
    model: SAC | None,
    seed: int,
) -> dict:
    """Roll out one episode. ``model=None`` means zero action (nominal only)."""
    obs, info = env.reset(seed=seed)

    rewards = []
    pos_errors = []
    rot_costs = []
    tau_norms = []
    action_norms = []
    positions = [ee_position(env)]

    zero_action = np.zeros(env.action_space.shape, dtype=np.float32)

    while True:
        if model is None:
            action = zero_action
        else:
            action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)

        rewards.append(float(reward))
        pos_errors.append(float(info["pos_error"]))
        rot_costs.append(float(info["rot_cost"]))
        tau_norms.append(float(info["tau_norm"]))
        action_norms.append(float(np.linalg.norm(action)))
        positions.append(ee_position(env))

        if terminated or truncated:
            break

    return {
        "return": float(np.sum(rewards)),
        "mean_pos_error": float(np.mean(pos_errors)),
        "max_pos_error": float(np.max(pos_errors)),
        "mean_rot_cost": float(np.mean(rot_costs)),
        "mean_tau_norm": float(np.mean(tau_norms)),
        "mean_action_norm": float(np.mean(action_norms)),
        "smoothness_mm": smoothness_mm(positions),
        "delay_steps": int(info["delay_steps"]),
    }


def evaluate_delay(
    base: ResidualTrackingConfig,
    model: SAC,
    delay: int,
    seed: int,
    trajectory_type: str,
) -> dict:
    config = fixed_config(base, delay, trajectory_type)

    env_zero = ResidualTrackingEnv(model_xml=MODEL_XML, config=config)
    env_policy = ResidualTrackingEnv(model_xml=MODEL_XML, config=config)

    zero = run_episode(env_zero, model=None, seed=seed)
    policy = run_episode(env_policy, model=model, seed=seed)

    return {
        "delay_steps": delay,
        "delay_ms": 1000.0 * delay * env_policy.control_dt,
        "zero_return": zero["return"],
        "policy_return": policy["return"],
        "zero_mean_pos_error": zero["mean_pos_error"],
        "policy_mean_pos_error": policy["mean_pos_error"],
        "zero_max_pos_error": zero["max_pos_error"],
        "policy_max_pos_error": policy["max_pos_error"],
        "zero_smoothness_mm": zero["smoothness_mm"],
        "policy_smoothness_mm": policy["smoothness_mm"],
        "zero_mean_tau_norm": zero["mean_tau_norm"],
        "policy_mean_tau_norm": policy["mean_tau_norm"],
        "policy_mean_action_norm": policy["mean_action_norm"],
    }


def print_row(row: dict) -> None:
    print(
        f"{row['delay_steps']:5d}  "
        f"{row['delay_ms']:7.1f}  "
        f"{100.0 * row['zero_mean_pos_error']:9.2f}  "
        f"{100.0 * row['policy_mean_pos_error']:9.2f}  "
        f"{100.0 * row['zero_max_pos_error']:9.2f}  "
        f"{100.0 * row['policy_max_pos_error']:9.2f}  "
        f"{row['zero_smoothness_mm']:9.3f}  "
        f"{row['policy_smoothness_mm']:9.3f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--policy-kind", choices=["best", "final"], default=POLICY_KIND)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=DELAY_STEPS,
        help="Delay values to sweep, in control steps.",
    )
    parser.add_argument(
        "--trajectory-type",
        choices=["circle", "figure_eight"],
        default="circle",
        help="Trajectory shape to sweep delays on.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    run_dir: Path = args.run_dir.resolve()
    config_path = run_dir / "config.yaml"
    model_path = policy_path(run_dir, args.policy_kind)

    if not config_path.exists():
        raise FileNotFoundError(f"Could not find run config: {config_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Could not find policy: {model_path}")

    _, base_tracking_config, training_config = load_experiment_config(config_path)
    model = SAC.load(str(model_path), device=training_config.device)

    output_csv = run_dir / f"delay_robustness_{args.policy_kind}_{args.trajectory_type}.csv"

    trained_max = base_tracking_config.control_delay_max_steps
    if trained_max > 0:
        note = (
            f"policy trained with delay 0-{trained_max} steps "
            f"(obs_steps={base_tracking_config.delay_obs_steps}); "
            "larger delays are out-of-distribution"
        )
    else:
        note = "policy trained with NO delay; every delay here is out-of-distribution"

    print("Control-delay robustness")
    print("========================")
    print("run:    ", run_dir)
    print("policy: ", model_path)
    print("seed:   ", args.seed)
    print("shape:  ", args.trajectory_type)
    print("note:  ", note)
    print()
    print(
        f"{'delay':>5s}  {'ms':>7s}  "
        f"{'zero_mean':>9s}  {'pol_mean':>9s}  "
        f"{'zero_max':>9s}  {'pol_max':>9s}  "
        f"{'zero_jit':>9s}  {'pol_jit':>9s}"
    )
    print(f"{'(steps)':>5s}  {'':>7s}  {'(cm)':>9s}  {'(cm)':>9s}  "
          f"{'(cm)':>9s}  {'(cm)':>9s}  {'(mm)':>9s}  {'(mm)':>9s}")
    print("-" * 86)

    rows = []
    for delay in args.delays:
        row = evaluate_delay(
            base_tracking_config,
            model,
            delay=delay,
            seed=args.seed,
            trajectory_type=args.trajectory_type,
        )
        rows.append(row)
        print_row(row)

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print()
    print("Saved CSV:")
    print(output_csv)


if __name__ == "__main__":
    main()
