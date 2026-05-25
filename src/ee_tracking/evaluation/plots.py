"""Matplotlib figures for the final evaluation.

Each function takes traces / results and a destination path, writes a PNG, and
returns the path. Plotting uses the non-interactive Agg backend so the module
is import-safe on a headless box.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ee_tracking.evaluation.rollout import SATURATION_THRESHOLD, EpisodeTrace  # noqa: E402
from ee_tracking.evaluation.suites import ScenarioResult  # noqa: E402


NOMINAL_COLOUR = "#888888"
RESIDUAL_COLOUR = "#1f77b4"
TARGET_COLOUR = "#d62728"


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_xyz_tracking(
    nominal: EpisodeTrace,
    residual: EpisodeTrace,
    path: Path,
    *,
    title: str = "",
) -> Path:
    """EE vs target position per world axis (x, y, z), nominal and residual."""
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    labels = ["x", "y", "z"]
    for i, ax in enumerate(axes):
        ax.plot(residual.t, residual.target_pos[:, i], color=TARGET_COLOUR,
                lw=2.0, ls="--", label="target")
        ax.plot(nominal.t, nominal.ee_pos[:, i], color=NOMINAL_COLOUR,
                lw=1.3, label="nominal EE")
        ax.plot(residual.t, residual.ee_pos[:, i], color=RESIDUAL_COLOUR,
                lw=1.3, label="residual EE")
        ax.set_ylabel(f"{labels[i]} (m)")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    axes[-1].set_xlabel("time (s)")
    if title:
        fig.suptitle(title)
    return _save(fig, path)


def plot_pos_error(
    nominal: EpisodeTrace,
    residual: EpisodeTrace,
    path: Path,
    *,
    title: str = "",
) -> Path:
    """Position-error time series in cm, nominal vs residual."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(nominal.t, 100.0 * nominal.pos_error, color=NOMINAL_COLOUR, label="nominal")
    ax.plot(residual.t, 100.0 * residual.pos_error, color=RESIDUAL_COLOUR, label="residual")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("position error (cm)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    if title:
        ax.set_title(title)
    return _save(fig, path)


def plot_action_saturation(
    residual: EpisodeTrace,
    path: Path,
    *,
    title: str = "",
) -> Path:
    """Per-axis residual action vs time, with the ±1 box edges marked."""
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    moment_labels = ["mu_x", "mu_y", "mu_z"]
    force_labels = ["phi_x", "phi_y", "phi_z"]
    for j in range(3):
        axes[0].plot(residual.t, residual.action[:, j], lw=1.0, label=moment_labels[j])
        axes[1].plot(residual.t, residual.action[:, 3 + j], lw=1.0, label=force_labels[j])
    for ax, name in zip(axes, ["moment (mu)", "force (phi)"]):
        for edge in (-1.0, 1.0):
            ax.axhline(edge, color="k", lw=0.8, ls=":")
        ax.axhline(SATURATION_THRESHOLD, color="r", lw=0.6, ls=":", alpha=0.5)
        ax.axhline(-SATURATION_THRESHOLD, color="r", lw=0.6, ls=":", alpha=0.5)
        ax.set_ylabel(name)
        ax.set_ylim(-1.15, 1.15)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", ncol=3, fontsize=8)
    axes[-1].set_xlabel("time (s)")
    if title:
        fig.suptitle(title)
    return _save(fig, path)


def plot_delay_sweep(results: list[ScenarioResult], path: Path, *, title: str = "") -> Path:
    """Position error and jitter vs actuation delay, nominal vs residual."""
    rows = sorted(
        [r for r in results if r.sweep_value is not None],
        key=lambda r: r.sweep_value,
    )
    delays = [r.sweep_value for r in rows]
    nom_pos = [r.nominal.get("mean_pos_error_cm") for r in rows]
    res_pos = [r.residual.get("mean_pos_error_cm") for r in rows]
    nom_jit = [r.nominal.get("smoothness_mm") for r in rows]
    res_jit = [r.residual.get("smoothness_mm") for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(delays, nom_pos, "o-", color=NOMINAL_COLOUR, label="nominal")
    ax1.plot(delays, res_pos, "o-", color=RESIDUAL_COLOUR, label="residual")
    ax1.set_xlabel("actuation delay (control steps)")
    ax1.set_ylabel("mean position error (cm)")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(delays, nom_jit, "o-", color=NOMINAL_COLOUR, label="nominal")
    ax2.plot(delays, res_jit, "o-", color=RESIDUAL_COLOUR, label="residual")
    ax2.set_xlabel("actuation delay (control steps)")
    ax2.set_ylabel("path jitter (mm)")
    ax2.grid(alpha=0.3)
    ax2.legend()
    if title:
        fig.suptitle(title)
    return _save(fig, path)


def plot_group_bars(results: list[ScenarioResult], path: Path, *, title: str = "") -> Path:
    """Grouped bar chart of nominal vs residual mean position error per scenario."""
    names = [r.name for r in results]
    nom = [r.nominal.get("mean_pos_error_cm") for r in results]
    res = [r.residual.get("mean_pos_error_cm") for r in results]

    x = np.arange(len(names))
    w = 0.4
    fig, ax = plt.subplots(figsize=(max(7, 0.5 * len(names)), 4.2))
    ax.bar(x - w / 2, nom, w, color=NOMINAL_COLOUR, label="nominal")
    ax.bar(x + w / 2, res, w, color=RESIDUAL_COLOUR, label="residual")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("mean position error (cm)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    if title:
        ax.set_title(title)
    return _save(fig, path)
