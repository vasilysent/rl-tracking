from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from ee_tracking.config import copy_config_to_run_dir, load_experiment_config
from ee_tracking.tracking_env import ResidualTrackingConfig, ResidualTrackingEnv


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_XML = (
    PROJECT_ROOT
    / "third_party"
    / "mujoco_menagerie"
    / "universal_robots_ur5e"
    / "scene_torque.xml"
)

CONFIG_PATH = PROJECT_ROOT / "configs" / "circle_tracking_random.yaml"

RUN_ROOT = PROJECT_ROOT / "runs" / "sac_residual"


def make_env(
    tracking_config: ResidualTrackingConfig,
    monitor_file: Path | None = None,
) -> Monitor:
    env = ResidualTrackingEnv(
        model_xml=MODEL_XML,
        config=tracking_config,
    )

    if monitor_file is None:
        return Monitor(env)

    return Monitor(env, filename=str(monitor_file))


def write_run_summary(
    run_dir: Path,
    config_path: Path,
    training_config,
) -> None:
    text = f"""SAC residual training run

MODEL_XML = {MODEL_XML}
CONFIG_PATH = {config_path}

seed = {training_config.seed}
total_timesteps = {training_config.total_timesteps}

learning_rate = {training_config.learning_rate}
buffer_size = {training_config.buffer_size}
learning_starts = {training_config.learning_starts}
batch_size = {training_config.batch_size}

gamma = {training_config.gamma}
tau = {training_config.tau}

train_freq = {training_config.train_freq}
gradient_steps = {training_config.gradient_steps}

eval_freq = {training_config.eval_freq}
n_eval_episodes = {training_config.n_eval_episodes}
checkpoint_freq = {training_config.checkpoint_freq}

device = {training_config.device}
"""

    (run_dir / "run_summary.txt").write_text(text)


def evaluate_one_episode(
    model: SAC,
    env: Monitor,
    seed: int,
) -> None:
    obs, info = env.reset(seed=seed)

    rewards = []
    pos_errors = []

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        rewards.append(float(reward))
        pos_errors.append(float(info["pos_error"]))

        if terminated or truncated:
            break

    rewards = np.array(rewards, dtype=float)
    pos_errors = np.array(pos_errors, dtype=float)

    print()
    print("Deterministic evaluation after training")
    print("---------------------------------------")
    print(f"episode return:          {np.sum(rewards):.4f}")
    print(f"mean reward per step:    {np.mean(rewards):.4f}")
    print(f"mean position error:     {np.mean(pos_errors):.5f} m")
    print(f"max position error:      {np.max(pos_errors):.5f} m")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the SAC residual tracking policy.")
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Experiment YAML config (default: circle_tracking_random.yaml).",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=1,
        help=(
            "Number of parallel environments (vectorization). 1 = single env "
            "(unchanged default). Set to <= number of vCPUs on a many-core "
            "machine to collect experience in parallel; gradient_steps is then "
            "set to n_envs to keep one update per collected transition."
        ),
    )
    parser.add_argument(
        "--gradient-steps",
        type=int,
        default=0,
        help=(
            "Override the number of gradient steps per iteration (vec mode only). "
            "0 = auto (= n_envs, one update per transition). Set lower than n_envs "
            "to collect with many envs while capping the (sequential, throughput-"
            "limiting) gradient work, e.g. --n-envs 24 --gradient-steps 16 gives a "
            "0.67 update ratio and ~2x the env-steps/s when gradient-bound."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()

    if not MODEL_XML.exists():
        raise FileNotFoundError(
            f"Could not find {MODEL_XML}\n"
            "Run this first:\n"
            "  python scripts/make_ur5e_torque_xml.py"
        )

    if not config_path.exists():
        raise FileNotFoundError(f"Could not find config: {config_path}")

    raw_config, tracking_config, training_config = load_experiment_config(config_path)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUN_ROOT / timestamp

    log_dir = run_dir / "logs"
    checkpoint_dir = run_dir / "checkpoints"
    best_model_dir = run_dir / "best_model"

    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_dir.mkdir(parents=True, exist_ok=True)

    copied_config_path = copy_config_to_run_dir(config_path, run_dir)
    write_run_summary(run_dir, copied_config_path, training_config)

    # Single env (default) keeps the plain code path. With --n-envs > 1 that many
    # simulations run in parallel (SubprocVecEnv = one process per env, across CPU
    # cores) and gradient_steps is raised to n_envs to keep one network update per
    # collected transition.
    if args.n_envs <= 1:
        train_env = make_env(tracking_config, log_dir / "monitor_train")
        train_freq = training_config.train_freq
        gradient_steps = training_config.gradient_steps
    else:
        train_env = make_vec_env(
            lambda: ResidualTrackingEnv(model_xml=MODEL_XML, config=tracking_config),
            n_envs=args.n_envs,
            seed=training_config.seed,
            monitor_dir=str(log_dir / "monitor_train"),
            vec_env_cls=SubprocVecEnv,
        )
        train_freq = 1
        # Default: one update per transition (= n_envs). An explicit
        # --gradient-steps decouples the (sequential, throughput-limiting)
        # gradient work from the number of collecting envs.
        gradient_steps = args.gradient_steps if args.gradient_steps > 0 else args.n_envs

    # Evaluation stays a single environment (episodes run sequentially).
    eval_env = make_env(tracking_config, log_dir / "monitor_eval")

    policy_kwargs = dict(
        net_arch=dict(
            pi=[128, 128],
            qf=[256, 256],
        )
    )

    model = SAC(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=training_config.learning_rate,
        buffer_size=training_config.buffer_size,
        learning_starts=training_config.learning_starts,
        batch_size=training_config.batch_size,
        tau=training_config.tau,
        gamma=training_config.gamma,
        train_freq=train_freq,
        gradient_steps=gradient_steps,
        ent_coef="auto",
        target_entropy="auto",
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(log_dir / "tensorboard"),
        verbose=1,
        seed=training_config.seed,
        device=training_config.device,
    )

    # Both callbacks count env.step() *calls*, and with a vec env each call
    # advances n_envs timesteps. Divide so the config values stay in timesteps
    # (e.g. eval_freq=10000 evaluates every 10k steps whether n_envs is 1 or 12).
    n_envs_eff = max(args.n_envs, 1)
    eval_freq_calls = max(training_config.eval_freq // n_envs_eff, 1)
    checkpoint_freq_calls = max(training_config.checkpoint_freq // n_envs_eff, 1)

    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq_calls,
        save_path=str(checkpoint_dir),
        name_prefix="sac_residual",
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(best_model_dir),
        log_path=str(log_dir / "eval"),
        eval_freq=eval_freq_calls,
        n_eval_episodes=training_config.n_eval_episodes,
        deterministic=True,
        render=False,
    )

    callbacks = CallbackList(
        [
            checkpoint_callback,
            eval_callback,
        ]
    )

    print()
    print("Starting SAC training")
    print("---------------------")
    print("run_dir:", run_dir)
    print("config:", copied_config_path)
    print("total timesteps:", training_config.total_timesteps)
    print("device:", training_config.device)
    print("n_envs:", args.n_envs, " (train_freq=%s, gradient_steps=%s)" % (train_freq, gradient_steps))
    print()

    interrupted = False

    try:
        model.learn(
            total_timesteps=training_config.total_timesteps,
            callback=callbacks,
            progress_bar=True,
            tb_log_name="sac_residual",
        )

    except KeyboardInterrupt:
        interrupted = True
        print()
        print("Training interrupted. Saving current model.")

    final_model_path = run_dir / "final_model"
    model.save(str(final_model_path))

    print()
    print("Saved final model:")
    print(final_model_path.with_suffix(".zip"))

    if not interrupted:
        evaluate_one_episode(
            model=model,
            env=eval_env,
            seed=training_config.seed + 100,
        )

    print()
    print("Run directory:")
    print(run_dir)


if __name__ == "__main__":
    main()