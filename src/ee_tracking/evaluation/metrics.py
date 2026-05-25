"""Metrics derived from an :class:`EpisodeTrace`.

Two levels:

* :func:`compute_metrics` reduces one episode to a flat
  :class:`EpisodeMetrics` (tracking accuracy, smoothness, residual effort,
  saturation, safety).
* :func:`aggregate_metrics` reduces a list of per-episode metrics to
  mean / std / max, for the randomised scenarios.

All accuracy numbers are reported in friendly units (cm, deg) so the tables and
plots read directly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ee_tracking.evaluation.rollout import SATURATION_THRESHOLD, EpisodeTrace


def smoothness_mm(positions: np.ndarray) -> float:
    """Mean L2 norm of the second difference of the EE path, in millimetres.

    A still or perfectly smooth path gives ~0; oscillation/jitter inflates it.
    This is the same jitter metric used by the delay-robustness study.
    """
    p = np.asarray(positions, dtype=float)
    if p.shape[0] < 3:
        return 0.0
    second_diff = p[2:] - 2.0 * p[1:-1] + p[:-2]
    return 1000.0 * float(np.mean(np.linalg.norm(second_diff, axis=1)))


@dataclass
class EpisodeMetrics:
    # Tracking accuracy. Orientation error is reported for every scenario,
    # including constant-orientation trajectories (where the moving position
    # target still induces some orientation drift through the arm).
    mean_pos_error_cm: float
    p95_pos_error_cm: float
    max_pos_error_cm: float
    rms_pos_error_cm: float
    mean_rot_deg: float
    p95_rot_deg: float
    max_rot_deg: float

    # Smoothness of the realised end-effector path.
    smoothness_mm: float

    # Command / motion smoothness (step-to-step deltas) and joint acceleration.
    mean_daction_norm: float         # mean ||a_t - a_{t-1}||
    p95_daction_norm: float
    mean_dtau_norm: float            # mean ||tau_t - tau_{t-1}||  (applied joint torque)
    p95_dtau_norm: float
    mean_qddot_norm: float           # mean ||qddot||  (joint acceleration)
    p95_qddot_norm: float

    # Residual effort and how often it hits the box edge.
    mean_action_norm: float
    saturation_frac: float          # fraction of steps with any |a_i| >= threshold
    mean_w_rl_norm: float

    # Torque / safety.
    mean_tau_norm: float             # commanded spring+residual torque norm
    mean_tau_applied_norm: float     # applied (post-clip) joint-torque norm
    actuator_clip_frac: float        # fraction of steps with any actuator at its torque limit
    mean_tau_limit_norm: float       # joint-limit reflex activity (0 = never near a limit)
    mean_joint_limit_cost: float

    return_: float
    n_steps: int

    def as_dict(self) -> dict:
        return asdict(self)


def _delta_norms(series: np.ndarray) -> np.ndarray:
    """Per-step L2 norm of the first difference of a (T, k) series."""
    if series.ndim != 2 or series.shape[0] < 2:
        return np.zeros(1)
    return np.linalg.norm(np.diff(series, axis=0), axis=1)


def compute_metrics(trace: EpisodeTrace) -> EpisodeMetrics:
    deg = 180.0 / np.pi
    per_axis_max = np.max(np.abs(trace.action), axis=1) if trace.action.size else np.zeros(1)
    saturation_frac = float(np.mean(per_axis_max >= SATURATION_THRESHOLD))

    daction = _delta_norms(trace.action)
    dtau = _delta_norms(trace.tau_applied)
    qddot = (
        np.linalg.norm(trace.qacc, axis=1) if trace.qacc.size else np.zeros(1)
    )
    tau_applied_norm = (
        np.linalg.norm(trace.tau_applied, axis=1) if trace.tau_applied.size else np.zeros(1)
    )

    return EpisodeMetrics(
        mean_pos_error_cm=100.0 * float(np.mean(trace.pos_error)),
        p95_pos_error_cm=100.0 * float(np.percentile(trace.pos_error, 95)),
        max_pos_error_cm=100.0 * float(np.max(trace.pos_error)),
        rms_pos_error_cm=100.0 * float(np.sqrt(np.mean(trace.pos_error**2))),
        mean_rot_deg=deg * float(np.mean(trace.rot_log_norm)),
        p95_rot_deg=deg * float(np.percentile(trace.rot_log_norm, 95)),
        max_rot_deg=deg * float(np.max(trace.rot_log_norm)),
        smoothness_mm=smoothness_mm(trace.ee_pos),
        mean_daction_norm=float(np.mean(daction)),
        p95_daction_norm=float(np.percentile(daction, 95)),
        mean_dtau_norm=float(np.mean(dtau)),
        p95_dtau_norm=float(np.percentile(dtau, 95)),
        mean_qddot_norm=float(np.mean(qddot)),
        p95_qddot_norm=float(np.percentile(qddot, 95)),
        mean_action_norm=float(np.mean(np.linalg.norm(trace.action, axis=1)))
        if trace.action.size
        else 0.0,
        saturation_frac=saturation_frac,
        mean_w_rl_norm=float(np.mean(trace.w_rl_norm)),
        mean_tau_norm=float(np.mean(trace.tau_norm)),
        mean_tau_applied_norm=float(np.mean(tau_applied_norm)),
        actuator_clip_frac=float(np.mean(trace.actuator_clipped))
        if trace.actuator_clipped.size
        else 0.0,
        mean_tau_limit_norm=float(np.mean(trace.tau_limit_norm)),
        mean_joint_limit_cost=float(np.mean(trace.joint_limit_cost)),
        return_=float(np.sum(trace.reward)),
        n_steps=trace.n_steps,
    )


@dataclass
class AggregateMetrics:
    """mean / std / max of each :class:`EpisodeMetrics` field over episodes."""

    n_episodes: int
    mean: dict
    std: dict
    max: dict

    def get(self, field: str, stat: str = "mean") -> float:
        return getattr(self, stat)[field]


def aggregate_metrics(per_episode: list[EpisodeMetrics]) -> AggregateMetrics:
    if not per_episode:
        raise ValueError("aggregate_metrics requires at least one episode")

    rows = [m.as_dict() for m in per_episode]
    fields = [f for f in rows[0] if f != "n_steps"]

    mean, std, mx = {}, {}, {}
    for f in fields:
        values = np.array([r[f] for r in rows], dtype=float)
        mean[f] = float(np.mean(values))
        std[f] = float(np.std(values))
        mx[f] = float(np.max(values))

    return AggregateMetrics(
        n_episodes=len(per_episode),
        mean=mean,
        std=std,
        max=mx,
    )


def improvement_percent(nominal: float, residual: float) -> float:
    """Percent reduction of ``residual`` relative to ``nominal`` (higher better)."""
    return 100.0 * (nominal - residual) / max(abs(nominal), 1e-12)
