"""Evaluation scenarios.

A *scenario* runs the nominal (zero-residual) controller and the learned
residual policy on identical seeds / trajectories, then aggregates per-episode
metrics. Scenarios are described declaratively in ``configs/evaluation.yaml``
and expanded here into :class:`ScenarioSpec` objects, so the exact set is
data-driven and easy to extend.

Scenario *types* (the ``type`` field in the YAML):

* ``generalisation_grid`` -- a deterministic radius / period / plane sweep on a
  single shape (circle or figure_eight), one episode per cell.
* ``randomised``          -- the training trajectory distribution for one shape
  (random radius / speed / plane / phase), many episodes.
* ``delay_sweep``         -- one shape, fixed trajectory, swept actuation delay.
* ``rotation``            -- a deterministic rotating SE(3) target (fixed axis /
  amplitude / period); ``radius=0`` gives pure fixed-origin rotation, ``>0``
  gives a combined translate+rotate path.
* ``unreachable_recover`` -- an oversized, partly out-of-reach path (floor-safe)
  to test saturate-and-recover.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np

from ee_tracking.evaluation.metrics import (
    AggregateMetrics,
    aggregate_metrics,
    compute_metrics,
)
from ee_tracking.evaluation.rollout import (
    DEFAULT_MODEL_XML,
    EpisodeTrace,
    TrajectoryFactory,
    make_env,
    rollout_episode,
)
from ee_tracking.mujoco_kinematics import site_transform_ew
from ee_tracking.tracking_env import ResidualTrackingConfig, ResidualTrackingEnv
from ee_tracking.trajectories import (
    CircleTrajectory,
    FigureEightTrajectory,
    RotatingTarget,
)


# -----------------------------------------------------------------------------
# Scenario specification and result
# -----------------------------------------------------------------------------


@dataclass
class ScenarioSpec:
    name: str
    group: str
    config: ResidualTrackingConfig
    n_episodes: int = 1
    seed: int = 100
    trajectory_factory: Optional[TrajectoryFactory] = None
    sweep_value: Optional[float] = None     # x-axis value for sweep groups (e.g. delay steps)
    description: str = ""


@dataclass
class ScenarioResult:
    name: str
    group: str
    nominal: AggregateMetrics
    residual: AggregateMetrics
    nominal_trace: EpisodeTrace
    residual_trace: EpisodeTrace
    sweep_value: Optional[float] = None
    description: str = ""


# -----------------------------------------------------------------------------
# Config derivation helpers
# -----------------------------------------------------------------------------


def _deterministic(base: ResidualTrackingConfig, shape: str, **over) -> ResidualTrackingConfig:
    """A pinned, single-shape config: no randomisation, no delay, no spin.

    Anything in ``over`` wins over these defaults (e.g. the delay sweep sets its
    own ``control_delay_*``).
    """
    overrides = dict(
        randomise_circle=False,
        randomise_orientation=False,
        control_delay_min_steps=0,
        control_delay_max_steps=0,
        trajectory_type=shape,
        trajectory_type_choices=(),
    )
    overrides.update(over)
    return replace(base, **overrides)


def _base_transform(env: ResidualTrackingEnv, config: ResidualTrackingConfig) -> np.ndarray:
    """World pose of the trajectory base frame, matching ``_make_trajectory``."""
    T = site_transform_ew(env.data, env.site_id).copy()
    T[:3, 3] += config.target_base_offset_world
    T[:3, :3] = T[:3, :3] @ config.target_rotation_offset
    return T


def _rotating_factory(
    config: ResidualTrackingConfig,
    *,
    shape: str,
    radius: float,
    period: float,
    plane: str,
    axis: np.ndarray,
    amplitude: float,
    rot_period: float,
) -> TrajectoryFactory:
    """Build a deterministic :class:`RotatingTarget` relative to the home pose."""

    def factory(env: ResidualTrackingEnv):
        T_base = _base_transform(env, config)
        if shape == "figure_eight":
            scale = float(config.figure_eight_size_scale)
            base = FigureEightTrajectory(
                T_base_vw=T_base,
                size=radius * scale,
                period=period * scale,
                plane=plane,
            )
        else:
            base = CircleTrajectory(
                T_base_vw=T_base,
                radius=radius,
                period=period,
                plane=plane,
            )
        return RotatingTarget(
            base=base,
            axis=np.asarray(axis, dtype=float),
            amplitude=amplitude,
            rot_period=rot_period,
        )

    return factory


# -----------------------------------------------------------------------------
# Scenario builders (one per YAML ``type``)
# -----------------------------------------------------------------------------


def _grid_specs(base: ResidualTrackingConfig, entry: dict, seed: int) -> list[ScenarioSpec]:
    shape = entry.get("shape", "circle")
    group = entry.get("group", "generalisation")
    cfg = _deterministic(base, shape, circle_plane="yz")

    r0 = cfg.circle_radius
    T0 = cfg.circle_period

    # "trained" = the radius/period/plane straight from the training config (the
    # in-distribution reference); the other cells perturb off it.
    cases: list[tuple[str, ResidualTrackingConfig]] = [("trained", cfg)]
    for rs in entry.get("radius_scales", [0.7, 0.85, 1.15, 1.3]):
        cases.append((f"radius_x{rs:.2f}", replace(cfg, circle_radius=rs * r0, circle_period=T0)))
    for ps in entry.get("period_scales", [0.75, 0.9, 1.1, 1.25]):
        cases.append((f"period_x{ps:.2f}", replace(cfg, circle_radius=r0, circle_period=ps * T0)))
    for plane in entry.get("planes", ["xy", "xz"]):
        cases.append((f"plane_{plane}", replace(cfg, circle_radius=r0, circle_period=T0, circle_plane=plane)))

    specs = []
    for i, (case, c) in enumerate(cases):
        specs.append(
            ScenarioSpec(
                name=f"{shape}/{case}",
                group=group,
                config=c,
                n_episodes=1,
                seed=seed + i,
                description=entry.get("description", ""),
            )
        )
    return specs


def _randomised_specs(base: ResidualTrackingConfig, entry: dict, seed: int, n_eps: int) -> list[ScenarioSpec]:
    shape = entry.get("shape", "circle")
    cfg = replace(
        base,
        randomise_circle=True,
        randomise_orientation=False,
        control_delay_min_steps=0,
        control_delay_max_steps=0,
        trajectory_type=shape,
        trajectory_type_choices=(),
    )
    return [
        ScenarioSpec(
            name=f"{shape}/randomised",
            group=entry.get("group", "generalisation"),
            config=cfg,
            n_episodes=int(entry.get("n_episodes", n_eps)),
            seed=seed,
            description=entry.get("description", ""),
        )
    ]


def _delay_specs(base: ResidualTrackingConfig, entry: dict, seed: int) -> list[ScenarioSpec]:
    shape = entry.get("shape", "figure_eight")
    delays = entry.get("delays", [0, 1, 2, 3, 4, 5, 6, 8])
    specs = []
    for d in delays:
        cfg = _deterministic(
            base,
            shape,
            control_delay_min_steps=int(d),
            control_delay_max_steps=int(d),
        )
        specs.append(
            ScenarioSpec(
                name=f"{shape}/delay{int(d):02d}",
                group=entry.get("group", "delay"),
                config=cfg,
                n_episodes=1,
                seed=seed,                  # same seed across delays -> only delay varies
                sweep_value=float(d),
                description=entry.get("description", ""),
            )
        )
    return specs


def _rotation_specs(base: ResidualTrackingConfig, entry: dict, seed: int) -> list[ScenarioSpec]:
    shape = entry.get("shape", "circle")
    radius = float(entry.get("radius", base.circle_radius))
    period = float(entry.get("period", base.circle_period))
    plane = entry.get("plane", "yz")
    axis = entry.get("axis", [0.0, 0.0, 1.0])
    amplitude = float(np.deg2rad(entry.get("amplitude_deg", 30.0)))
    rot_period = float(entry.get("rot_period", 8.0))

    cfg = _deterministic(base, shape, circle_radius=radius, circle_period=period, circle_plane=plane)
    factory = _rotating_factory(
        cfg,
        shape=shape,
        radius=radius,
        period=period,
        plane=plane,
        axis=np.asarray(axis, dtype=float),
        amplitude=amplitude,
        rot_period=rot_period,
    )
    return [
        ScenarioSpec(
            name=entry.get("name", "rotation"),
            group=entry.get("group", "rotation"),
            config=cfg,
            n_episodes=int(entry.get("n_episodes", 1)),
            seed=seed,
            trajectory_factory=factory,
            description=entry.get("description", ""),
        )
    ]


def _unreachable_specs(base: ResidualTrackingConfig, entry: dict, seed: int) -> list[ScenarioSpec]:
    shape = entry.get("shape", "circle")
    radius = float(entry.get("radius", 0.30))
    plane = entry.get("plane", "xy")
    period = float(entry.get("period", base.circle_period))
    cfg = _deterministic(base, shape, circle_radius=radius, circle_period=period, circle_plane=plane)
    return [
        ScenarioSpec(
            name=entry.get("name", f"unreachable_r{radius:.2f}_{plane}"),
            group=entry.get("group", "unreachable"),
            config=cfg,
            n_episodes=int(entry.get("n_episodes", 1)),
            seed=seed,
            description=entry.get("description", ""),
        )
    ]


_BUILDERS = {
    "generalisation_grid": lambda base, e, seed, n: _grid_specs(base, e, seed),
    "randomised": lambda base, e, seed, n: _randomised_specs(base, e, seed, n),
    "delay_sweep": lambda base, e, seed, n: _delay_specs(base, e, seed),
    "rotation": lambda base, e, seed, n: _rotation_specs(base, e, seed),
    "unreachable_recover": lambda base, e, seed, n: _unreachable_specs(base, e, seed),
}


def build_scenarios(
    base_config: ResidualTrackingConfig,
    scenarios_cfg: list[dict],
    *,
    default_seed: int = 100,
    default_n_episodes: int = 10,
) -> list[ScenarioSpec]:
    """Expand the YAML ``scenarios`` list into concrete :class:`ScenarioSpec`."""
    specs: list[ScenarioSpec] = []
    for entry in scenarios_cfg:
        if not entry.get("enabled", True):
            continue
        kind = entry["type"]
        if kind not in _BUILDERS:
            raise ValueError(f"Unknown scenario type: {kind!r}")
        seed = int(entry.get("seed", default_seed))
        specs.extend(_BUILDERS[kind](base_config, entry, seed, default_n_episodes))
    return specs


# -----------------------------------------------------------------------------
# Running
# -----------------------------------------------------------------------------


def run_scenario(
    spec: ScenarioSpec,
    model,
    model_xml: Path | str = DEFAULT_MODEL_XML,
) -> ScenarioResult:
    """Run one scenario for both nominal and residual on matched seeds."""
    env_nom = make_env(spec.config, model_xml)
    env_pol = make_env(spec.config, model_xml)

    nom_metrics, pol_metrics = [], []
    nom_trace0 = pol_trace0 = None

    for i in range(spec.n_episodes):
        s = spec.seed + i
        tn = rollout_episode(
            env_nom, model=None, seed=s, trajectory_factory=spec.trajectory_factory
        )
        tp = rollout_episode(
            env_pol, model=model, seed=s, trajectory_factory=spec.trajectory_factory
        )
        nom_metrics.append(compute_metrics(tn))
        pol_metrics.append(compute_metrics(tp))
        if i == 0:
            nom_trace0, pol_trace0 = tn, tp

    return ScenarioResult(
        name=spec.name,
        group=spec.group,
        nominal=aggregate_metrics(nom_metrics),
        residual=aggregate_metrics(pol_metrics),
        nominal_trace=nom_trace0,
        residual_trace=pol_trace0,
        sweep_value=spec.sweep_value,
        description=spec.description,
    )
