"""Copy a trained run's model + config into results/final/.

This makes the final evaluation self-contained: results/final/ holds its own
model.zip and config.yaml, so run_final_evaluation.py / record_final_videos.py
never depend on a timestamped runs/ folder being present.

Usage:
    python scripts/prepare_final_model.py --run-dir runs/sac_residual/<timestamp>
    python scripts/prepare_final_model.py --run-dir <...> --policy-kind final
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_FINAL = PROJECT_ROOT / "results" / "final"


def policy_path(run_dir: Path, policy_kind: str) -> Path:
    if policy_kind == "final":
        return run_dir / "final_model.zip"
    if policy_kind == "best":
        return run_dir / "best_model" / "best_model.zip"
    raise ValueError(f"Unknown policy kind: {policy_kind!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--policy-kind", choices=["best", "final"], default="best")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_FINAL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir: Path = args.run_dir.resolve()
    results_dir: Path = args.results_dir.resolve()

    model_src = policy_path(run_dir, args.policy_kind)
    config_src = run_dir / "config.yaml"

    if not model_src.exists():
        raise FileNotFoundError(f"Model not found: {model_src}")
    if not config_src.exists():
        raise FileNotFoundError(f"Config not found: {config_src}")

    results_dir.mkdir(parents=True, exist_ok=True)
    model_dst = results_dir / "model.zip"
    config_dst = results_dir / "config.yaml"

    shutil.copy2(model_src, model_dst)
    shutil.copy2(config_src, config_dst)

    # Record provenance so the source run of the final model is always known.
    (results_dir / "MODEL_SOURCE.txt").write_text(
        f"run_dir:     {run_dir}\n"
        f"policy_kind: {args.policy_kind}\n"
        f"model_src:   {model_src}\n"
        f"config_src:  {config_src}\n",
        encoding="utf-8",
    )

    print(f"Copied model  -> {model_dst}")
    print(f"Copied config -> {config_dst}")
    print(f"Provenance    -> {results_dir / 'MODEL_SOURCE.txt'}")


if __name__ == "__main__":
    main()
