"""Turn :class:`ScenarioResult` objects into CSV and Markdown tables.

Every row is a nominal-vs-residual comparison on one scenario, so the tables
read as "what the learned residual gains over the geometric-spring nominal."
"""

from __future__ import annotations

import csv
from pathlib import Path

from ee_tracking.evaluation.metrics import improvement_percent
from ee_tracking.evaluation.suites import ScenarioResult


def scenario_row(result: ScenarioResult) -> dict:
    """Flat dict (one comparison row) for a scenario.

    Position (cm) and orientation (deg) accuracy each get mean / 95th-percentile
    / max, for both the nominal and the residual. mean and p95 are averaged over
    episodes; max is the worst across episodes (true worst case). Single-episode
    scenarios collapse all three stats to that one episode.
    """
    nom, pol = result.nominal, result.residual
    return {
        "group": result.group,
        "scenario": result.name,
        "sweep_value": "" if result.sweep_value is None else result.sweep_value,
        "n_episodes": pol.n_episodes,
        # Position accuracy (cm).
        "nominal_pos_mean_cm": nom.get("mean_pos_error_cm"),
        "residual_pos_mean_cm": pol.get("mean_pos_error_cm"),
        "nominal_pos_p95_cm": nom.get("p95_pos_error_cm"),
        "residual_pos_p95_cm": pol.get("p95_pos_error_cm"),
        "nominal_pos_max_cm": nom.get("max_pos_error_cm", "max"),
        "residual_pos_max_cm": pol.get("max_pos_error_cm", "max"),
        "pos_improvement_pct": improvement_percent(
            nom.get("mean_pos_error_cm"), pol.get("mean_pos_error_cm")
        ),
        # Orientation accuracy (deg) -- reported even for constant-orientation paths.
        "nominal_rot_mean_deg": nom.get("mean_rot_deg"),
        "residual_rot_mean_deg": pol.get("mean_rot_deg"),
        "nominal_rot_p95_deg": nom.get("p95_rot_deg"),
        "residual_rot_p95_deg": pol.get("p95_rot_deg"),
        # Command / motion smoothness (residual policy -- the action delta is
        # structurally zero for the nominal). Step-to-step delta norms + qddot.
        "residual_daction_mean": pol.get("mean_daction_norm"),
        "residual_daction_p95": pol.get("p95_daction_norm"),
        "residual_dtau_mean": pol.get("mean_dtau_norm"),
        "residual_dtau_p95": pol.get("p95_dtau_norm"),
        "residual_qddot_mean": pol.get("mean_qddot_norm"),
        "residual_qddot_p95": pol.get("p95_qddot_norm"),
        # Effort / saturation, both controllers (used by the unreachable table).
        "nominal_tau_applied_norm": nom.get("mean_tau_applied_norm"),
        "residual_tau_applied_norm": pol.get("mean_tau_applied_norm"),
        "nominal_clip_pct": 100.0 * nom.get("actuator_clip_frac"),
        "residual_clip_pct": 100.0 * pol.get("actuator_clip_frac"),
        "nominal_qddot_mean": nom.get("mean_qddot_norm"),
        "nominal_dtau_mean": nom.get("mean_dtau_norm"),
        # Other smoothness / effort / safety -- kept in the CSV.
        "nominal_smooth_mm": nom.get("smoothness_mm"),
        "residual_smooth_mm": pol.get("smoothness_mm"),
        "residual_action_norm": pol.get("mean_action_norm"),
        "residual_box_saturation_pct": 100.0 * pol.get("saturation_frac"),
        "residual_tau_limit": pol.get("mean_tau_limit_norm"),
    }


def write_csv(rows: list[dict], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _fmt(value, spec: str = ".3g") -> str:
    if isinstance(value, float):
        return format(value, spec)
    return str(value)


def to_markdown(
    rows: list[dict],
    columns: list[tuple[str, str]],
    path: Path,
    *,
    title: str | None = None,
    floatfmt: str = ".3g",
) -> Path:
    """Write a Markdown table.

    ``columns`` is a list of ``(key, header)`` pairs selecting and labelling the
    columns in order.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    keys = [k for k, _ in columns]
    headers = [h for _, h in columns]

    lines = []
    if title:
        lines.append(f"### {title}")
        lines.append("")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        cells = [_fmt(row.get(k, ""), floatfmt) for k in keys]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    text = "\n".join(lines)
    path.write_text(text, encoding="utf-8")
    return path


# Accuracy columns: position (cm) and orientation (deg), each mean / p95 / max,
# nominal vs residual paired so each metric is a direct comparison. (max is
# omitted for orientation -- mean/p95 suffice, and max would just be the worst
# transient.) These are the metrics the report tables surface.
_POS_ROT_COLUMNS = [
    ("nominal_pos_mean_cm", "pos mean nom (cm)"),
    ("residual_pos_mean_cm", "pos mean res (cm)"),
    ("nominal_pos_p95_cm", "pos p95 nom (cm)"),
    ("residual_pos_p95_cm", "pos p95 res (cm)"),
    ("nominal_pos_max_cm", "pos max nom (cm)"),
    ("residual_pos_max_cm", "pos max res (cm)"),
    ("nominal_rot_mean_deg", "rot mean nom (deg)"),
    ("residual_rot_mean_deg", "rot mean res (deg)"),
    ("nominal_rot_p95_deg", "rot p95 nom (deg)"),
    ("residual_rot_p95_deg", "rot p95 res (deg)"),
]

ACCURACY_COLUMNS = [("scenario", "scenario")] + _POS_ROT_COLUMNS

DELAY_COLUMNS = [("sweep_value", "delay (steps)")] + _POS_ROT_COLUMNS

# Smoothness / effort of the residual policy: step-to-step command deltas, joint
# acceleration, applied-torque norm, and saturation. Two saturation columns,
# because they are different limits: "act-box sat" is the residual ACTION hitting
# its [-1,1] box (the policy running out of commanded authority -- the binding
# constraint here), while "motor clip" is the applied joint torque hitting the
# actuator's force limit (~0 in practice; the motors are never the bottleneck).
_SMOOTHNESS_COLUMNS = [
    ("residual_daction_mean", "mean |Δa|"),
    ("residual_daction_p95", "p95 |Δa|"),
    ("residual_dtau_mean", "mean |Δτ| (Nm)"),
    ("residual_dtau_p95", "p95 |Δτ| (Nm)"),
    ("residual_qddot_mean", "mean ‖q̈‖ (rad/s²)"),
    ("residual_qddot_p95", "p95 ‖q̈‖ (rad/s²)"),
    ("residual_tau_applied_norm", "‖τ‖ (Nm)"),
    ("residual_box_saturation_pct", "act-box sat (%)"),
    ("residual_clip_pct", "motor clip (%)"),
]

SMOOTHNESS_COLUMNS = [("scenario", "scenario")] + _SMOOTHNESS_COLUMNS

SMOOTHNESS_DELAY_COLUMNS = [("sweep_value", "delay (steps)")] + _SMOOTHNESS_COLUMNS

# Effort / saturation comparison (nominal vs residual) -- for the unreachable case:
# how often the actuators clip, the joint-torque norm, and (residual) how often
# the policy's action box saturates while the target is out of reach.
EFFORT_COLUMNS = [
    ("scenario", "scenario"),
    ("residual_box_saturation_pct", "act-box sat res (%)"),
    ("nominal_clip_pct", "motor clip nom (%)"),
    ("residual_clip_pct", "motor clip res (%)"),
    ("nominal_tau_applied_norm", "‖τ‖ nom (Nm)"),
    ("residual_tau_applied_norm", "‖τ‖ res (Nm)"),
]
