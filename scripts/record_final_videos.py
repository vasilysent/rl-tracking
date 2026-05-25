"""Render the final-evaluation videos into results/final/videos/.

Reads the `videos:` list from configs/evaluation.yaml and the self-contained
results/final/ model + config. Each clip shows the EE frame (solid) tracking
the target frame (faded), and is recorded for both the residual policy and the
nominal (zero-residual) controller.

    python scripts/record_final_videos.py
    python scripts/record_final_videos.py --only figure_eight unreachable
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import yaml
from stable_baselines3 import SAC

from ee_tracking.config import load_experiment_config
from ee_tracking.evaluation.rollout import DEFAULT_MODEL_XML, make_env
from ee_tracking.evaluation.suites import _deterministic, _rotating_factory
from ee_tracking.mujoco_kinematics import site_transform_ew
from ee_tracking.mujoco_visualization import add_frame


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_FINAL = PROJECT_ROOT / "results" / "final"
EVAL_CONFIG = PROJECT_ROOT / "configs" / "evaluation.yaml"

WIDTH, HEIGHT = 1280, 720
RENDER_EVERY = 2


def make_camera() -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.array([-0.35, -0.25, 0.45])
    # Faces the front of the end-effector and its frame triad, looking across the
    # yz plane, zoomed in on the arm.
    cam.distance = 1.9
    cam.azimuth = 45.0
    cam.elevation = -25.0
    return cam


def draw_frames(renderer: mujoco.Renderer, T_ew: np.ndarray, T_vw: np.ndarray) -> None:
    scene = renderer.scene
    add_frame(scene, np.eye(4), length=0.25, radius=0.004, alpha=1.0)
    add_frame(scene, T_ew, length=0.13, radius=0.006, alpha=1.0)
    add_frame(scene, T_vw, length=0.15, radius=0.006, alpha=0.45)


def build_config(base, clip: dict):
    shape = clip.get("shape", "circle")
    delay = int(clip.get("delay_steps", 0))

    # A "random" clip samples a trajectory from the training distribution
    # (random radius/speed/plane/phase, constant orientation, reachable).
    if clip.get("random", False):
        choices = tuple(clip.get("shapes", ["circle", "figure_eight"]))
        return replace(
            base,
            randomise_circle=True,
            randomise_orientation=False,
            unreachable_fraction=0.0,
            control_delay_min_steps=delay,
            control_delay_max_steps=delay,
            trajectory_type=shape,
            trajectory_type_choices=choices,
        )

    over = {"control_delay_min_steps": delay, "control_delay_max_steps": delay}
    if "plane" in clip:
        over["circle_plane"] = clip["plane"]
    if "radius" in clip:
        over["circle_radius"] = float(clip["radius"])
    if "period" in clip:
        over["circle_period"] = float(clip["period"])
    return _deterministic(base, shape, **over)


def trajectory_factory(config, clip: dict):
    if "axis" not in clip:
        return None
    return _rotating_factory(
        config,
        shape=clip.get("shape", "circle"),
        radius=float(clip.get("radius", config.circle_radius)),
        period=float(clip.get("period", config.circle_period)),
        plane=clip.get("plane", "yz"),
        axis=np.asarray(clip["axis"], dtype=float),
        amplitude=float(np.deg2rad(clip.get("amplitude_deg", 30.0))),
        rot_period=float(clip.get("rot_period", 8.0)),
    )


def record_clip(env, model, clip, output_dir, model_xml, controller="residual") -> Path:
    """Record one clip. ``controller`` is "residual" (use the policy) or
    "nominal" (zero residual -- the geometric-spring controller alone)."""
    use_nominal = controller == "nominal"
    seed = int(clip.get("seed", 0))
    factory = trajectory_factory(env.cfg, clip)

    obs, _ = env.reset(seed=seed)
    if factory is not None:
        env.trajectory = factory(env)
        obs, _ = env._make_observation()

    fps = 1.0 / (env.control_dt * RENDER_EVERY)
    out = output_dir / f"{clip['name']}_{controller}.mp4"
    writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=8)

    cam = make_camera()
    renderer = mujoco.Renderer(env.model, height=HEIGHT, width=WIDTH)
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    n_steps = int(env.cfg.episode_duration / env.control_dt)

    errs = []
    try:
        for k in range(n_steps):
            action = zero if use_nominal else model.predict(obs, deterministic=True)[0]
            obs, reward, terminated, truncated, info = env.step(action)
            errs.append(float(info["pos_error"]))
            if k % RENDER_EVERY == 0:
                mujoco.mj_forward(env.model, env.data)
                T_ew = site_transform_ew(env.data, env.site_id)
                T_vw, _, _ = env.trajectory.evaluate(float(env.data.time))
                renderer.update_scene(env.data, camera=cam)
                draw_frames(renderer, T_ew, T_vw)
                writer.append_data(renderer.render())
            if terminated or truncated:
                break
    finally:
        writer.close()
        renderer.close()

    print(f"  {out.name}: mean {100 * np.mean(errs):.2f} cm  max {100 * np.max(errs):.2f} cm")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_FINAL)
    parser.add_argument("--eval-config", type=Path, default=EVAL_CONFIG)
    parser.add_argument("--model-xml", type=Path, default=DEFAULT_MODEL_XML)
    parser.add_argument("--only", nargs="+", default=None, help="Render only these clip names.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.resolve()
    eval_cfg = yaml.safe_load(args.eval_config.read_text(encoding="utf-8"))

    model_path = results_dir / eval_cfg.get("model", "model.zip")
    config_path = results_dir / eval_cfg.get("config", "config.yaml")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run prepare_final_model.py first.")

    _, base_config, training_config = load_experiment_config(config_path)
    model = SAC.load(str(model_path), device=training_config.device)

    clips = eval_cfg.get("videos", [])
    if args.only:
        clips = [c for c in clips if c["name"] in set(args.only)]

    output_dir = results_dir / "videos"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Each clip is recorded for both controllers (residual policy and nominal
    # zero-residual baseline) so they can be compared side by side.
    print(f"Recording {len(clips)} clip(s) x 2 controllers -> {output_dir}\n")
    for clip in clips:
        print(f"[{clip['name']}]")
        config = build_config(base_config, clip)
        config = replace(config, episode_duration=base_config.episode_duration)
        for controller in ("residual", "nominal"):
            env = make_env(config, args.model_xml)
            env.model.vis.global_.offwidth = WIDTH
            env.model.vis.global_.offheight = HEIGHT
            record_clip(env, model, clip, output_dir, args.model_xml, controller=controller)

    print(f"\nDone. Videos in {output_dir}")


if __name__ == "__main__":
    main()
