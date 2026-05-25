from __future__ import annotations

from pathlib import Path

import numpy as np
from stable_baselines3.common.env_checker import check_env

from ee_tracking.tracking_env import ResidualTrackingEnv, ResidualTrackingConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_XML = (
    PROJECT_ROOT
    / "third_party"
    / "mujoco_menagerie"
    / "universal_robots_ur5e"
    / "scene_torque.xml"
)


def run_zero_action_rollout(env: ResidualTrackingEnv, steps: int = 200) -> None:
    print()
    print("Zero-action rollout")
    print("-------------------")

    obs, info = env.reset(seed=0)

    print("initial obs shape:", obs.shape)
    print("initial info:", info)

    action = np.zeros(env.action_space.shape, dtype=np.float32)

    for k in range(steps):
        obs, reward, terminated, truncated, info = env.step(action)

        if k % 25 == 0:
            print(
                f"k={k:4d}  "
                f"t={info['t']:6.3f}  "
                f"reward={reward:10.4f}  "
                f"pos_error={info['pos_error']:.5f}  "
                f"W_rl_norm={info['W_rl_norm']:.5f}  "
                f"tau_norm={info['tau_norm']:.5f}"
            )

        if terminated or truncated:
            print("episode ended")
            break


def run_random_action_rollout(env: ResidualTrackingEnv, steps: int = 200) -> None:
    print()
    print("Random-action rollout")
    print("---------------------")

    obs, info = env.reset(seed=1)

    for k in range(steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        if k % 25 == 0:
            print(
                f"k={k:4d}  "
                f"t={info['t']:6.3f}  "
                f"reward={reward:10.4f}  "
                f"pos_error={info['pos_error']:.5f}  "
                f"W_rl_norm={info['W_rl_norm']:.5f}  "
                f"tau_norm={info['tau_norm']:.5f}"
            )

        if not np.all(np.isfinite(obs)):
            raise RuntimeError("Observation contains NaN or Inf.")

        if not np.isfinite(reward):
            raise RuntimeError("Reward is NaN or Inf.")

        if terminated or truncated:
            print("episode ended")
            break


def main() -> None:
    if not MODEL_XML.exists():
        raise FileNotFoundError(
            f"Could not find {MODEL_XML}\n"
            "Run this first:\n"
            "  python scripts/make_ur5e_torque_xml.py"
        )

    cfg = ResidualTrackingConfig()

    env = ResidualTrackingEnv(
        model_xml=MODEL_XML,
        config=cfg,
    )

    print("Environment created.")
    print("observation_space:", env.observation_space)
    print("action_space:", env.action_space)
    print("control_dt:", env.control_dt)
    print("frame_skip:", env.frame_skip)

    print()
    print("Running Stable-Baselines3 check_env...")
    check_env(env, warn=True, skip_render_check=True)
    print("check_env passed.")

    run_zero_action_rollout(env, steps=200)
    run_random_action_rollout(env, steps=200)

    print()
    print("Environment smoke test completed.")


if __name__ == "__main__":
    main()