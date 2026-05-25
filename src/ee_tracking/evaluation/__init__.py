"""Reusable evaluation toolkit for the residual tracking policy.

Pipeline:

    rollout  -> one EpisodeTrace per episode (nominal or residual)
    metrics  -> per-episode + aggregate metrics from traces
    suites   -> declarative scenarios (built from configs/evaluation.yaml)
    tables   -> CSV / Markdown comparison tables
    plots    -> matplotlib figures

The scripts ``run_final_evaluation.py`` and ``record_final_videos.py`` wire
these together against a self-contained ``results/final/`` (model + config),
so the final results never depend on a timestamped run folder.
"""

from ee_tracking.evaluation.metrics import (
    AggregateMetrics,
    EpisodeMetrics,
    aggregate_metrics,
    compute_metrics,
    improvement_percent,
)
from ee_tracking.evaluation.rollout import (
    DEFAULT_MODEL_XML,
    EpisodeTrace,
    make_env,
    rollout_episode,
)
from ee_tracking.evaluation.suites import (
    ScenarioResult,
    ScenarioSpec,
    build_scenarios,
    run_scenario,
)

__all__ = [
    "AggregateMetrics",
    "EpisodeMetrics",
    "aggregate_metrics",
    "compute_metrics",
    "improvement_percent",
    "DEFAULT_MODEL_XML",
    "EpisodeTrace",
    "make_env",
    "rollout_episode",
    "ScenarioResult",
    "ScenarioSpec",
    "build_scenarios",
    "run_scenario",
]
