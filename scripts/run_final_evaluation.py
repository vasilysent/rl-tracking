"""Final evaluation: run every scenario in configs/evaluation.yaml against the
self-contained results/final/ model and write tables + plots + a report.

    python scripts/prepare_final_model.py --run-dir runs/sac_residual/<ts>  # once
    python scripts/run_final_evaluation.py                                  # then this

Outputs (all under results/final/):
    tables/summary.csv          one comparison row per scenario
    tables/*.md                 per-group Markdown tables
    plots/*.png                 tracking / error / saturation / sweep figures
    report.md                   stitched summary linking the above
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import yaml
from stable_baselines3 import SAC

from ee_tracking.config import load_experiment_config
from ee_tracking.evaluation import plots, tables
from ee_tracking.evaluation.rollout import DEFAULT_MODEL_XML
from ee_tracking.evaluation.suites import build_scenarios, run_scenario


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_FINAL = PROJECT_ROOT / "results" / "final"
EVAL_CONFIG = PROJECT_ROOT / "configs" / "evaluation.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_FINAL)
    parser.add_argument("--eval-config", type=Path, default=EVAL_CONFIG)
    parser.add_argument("--model-xml", type=Path, default=DEFAULT_MODEL_XML)
    parser.add_argument(
        "--only-group",
        default=None,
        help="Restrict to one scenario group (generalisation/delay/rotation/se3/unreachable).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir: Path = args.results_dir.resolve()

    eval_cfg = yaml.safe_load(args.eval_config.read_text(encoding="utf-8"))
    model_path = results_dir / eval_cfg.get("model", "model.zip")
    config_path = results_dir / eval_cfg.get("config", "config.yaml")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Run scripts/prepare_final_model.py first to populate results/final/."
        )
    if not config_path.exists():
        raise FileNotFoundError(f"Env config not found: {config_path}")

    _, base_config, training_config = load_experiment_config(config_path)
    model = SAC.load(str(model_path), device=training_config.device)

    defaults = eval_cfg.get("defaults", {})
    specs = build_scenarios(
        base_config,
        eval_cfg.get("scenarios", []),
        default_seed=int(defaults.get("seed", 100)),
        default_n_episodes=int(defaults.get("n_episodes", 10)),
    )
    if args.only_group:
        specs = [s for s in specs if s.group == args.only_group]

    tables_dir = results_dir / "tables"
    plots_dir = results_dir / "plots"

    print("Final evaluation")
    print("================")
    print("model: ", model_path)
    print("config:", config_path)
    print("scenarios:", len(specs))
    print()

    results = []
    by_group = defaultdict(list)
    for i, spec in enumerate(specs, 1):
        print(f"[{i}/{len(specs)}] {spec.group}/{spec.name} "
              f"(eps={spec.n_episodes}) ...", flush=True)
        result = run_scenario(spec, model, model_xml=args.model_xml)
        results.append(result)
        by_group[spec.group].append(result)
        print(
            f"      nominal {result.nominal.get('mean_pos_error_cm'):6.2f} cm  "
            f"residual {result.residual.get('mean_pos_error_cm'):6.2f} cm"
        )

    # --- tables ---------------------------------------------------------------
    rows = [tables.scenario_row(r) for r in results]
    csv_path = tables.write_csv(rows, tables_dir / "summary.csv")
    print(f"\nWrote {csv_path}")

    report_lines = ["# Final evaluation", ""]
    report_lines.append(f"- model: `{model_path.relative_to(results_dir)}`")
    report_lines.append(f"- env config: `{config_path.relative_to(results_dir)}`")
    report_lines.append(f"- scenarios: {len(results)}")
    report_lines.append("")
    report_lines.append("Each row compares the **nominal** zero-residual controller "
                        "with the **residual** policy on identical seeds.")
    report_lines.append("")

    # Accuracy tables (position cm + orientation deg: mean / p95 / max).
    report_lines.append("## Accuracy\n")
    for group, group_results in by_group.items():
        is_delay = group == "delay"
        columns = tables.DELAY_COLUMNS if is_delay else tables.ACCURACY_COLUMNS
        group_rows = [tables.scenario_row(r) for r in group_results]
        md_path = tables_dir / f"{group}.md"
        tables.to_markdown(group_rows, columns, md_path, title=group)
        report_lines.append(md_path.read_text(encoding="utf-8"))

    # Smoothness / effort tables (residual policy): command-delta norms, joint
    # acceleration, applied-torque norm, actuator-clipping fraction.
    report_lines.append("## Smoothness & effort (residual policy)\n")
    report_lines.append(
        "*act-box sat* = residual action at its ±1 box (the policy's authority "
        "limit, the binding constraint). *motor clip* = applied joint torque at "
        "the actuator force limit; it stays ≈0 because the residual wrench maps "
        "through the Jacobian to modest joint torques, so the motors are never "
        "the bottleneck.\n"
    )
    for group, group_results in by_group.items():
        is_delay = group == "delay"
        columns = tables.SMOOTHNESS_DELAY_COLUMNS if is_delay else tables.SMOOTHNESS_COLUMNS
        group_rows = [tables.scenario_row(r) for r in group_results]
        md_path = tables_dir / f"{group}_smoothness.md"
        tables.to_markdown(group_rows, columns, md_path, title=group)
        report_lines.append(md_path.read_text(encoding="utf-8"))

    # Unreachable: nominal-vs-residual actuator clipping and joint-torque norm,
    # the key effort signature of saturate-and-recover.
    if by_group.get("unreachable"):
        unreachable_rows = [tables.scenario_row(r) for r in by_group["unreachable"]]
        md_path = tables_dir / "unreachable_effort.md"
        tables.to_markdown(
            unreachable_rows, tables.EFFORT_COLUMNS, md_path,
            title="unreachable: actuator clipping & torque (nominal vs residual)",
        )
        report_lines.append("## Unreachable: clipping & torque\n")
        report_lines.append(md_path.read_text(encoding="utf-8"))

    # --- plots ----------------------------------------------------------------
    # Detailed per-scenario tracking plots would be 3 x (every grid cell) and
    # drown the report, so the big sweeps (generalisation grid, delay sweep) are
    # summarized by their table + a bar/line chart, and detailed xyz/error/action
    # plots are kept for the representative scenarios only.
    delay_max = max(
        (r.sweep_value for r in by_group.get("delay", []) if r.sweep_value is not None),
        default=None,
    )

    def wants_detail(r) -> bool:
        if r.group == "generalisation":
            return r.name.endswith(("trained", "randomised"))
        if r.group == "delay":
            return r.sweep_value in (0.0, delay_max)
        return True  # rotation / se3 / unreachable are single, always detailed

    report_lines.append("## Per-group summaries\n")
    for group, group_results in by_group.items():
        # A bar chart of a single scenario is just two bars (redundant with the
        # table), so only chart groups that compare multiple scenarios. The delay
        # group is summarized by its sweep line plot below, so skip its bars.
        if len(group_results) < 2 or group == "delay":
            continue
        bar = plots.plot_group_bars(
            group_results, plots_dir / f"bars__{group}.png",
            title=f"{group}: mean position error",
        )
        report_lines.append(f"![{bar.name}](plots/{bar.name})\n")
    if by_group.get("delay"):
        dp = plots.plot_delay_sweep(
            by_group["delay"], plots_dir / "delay_sweep.png", title="Delay robustness",
        )
        report_lines.append(f"![{dp.name}](plots/{dp.name})\n")

    report_lines.append("## Detailed scenarios\n")
    for result in results:
        if not wants_detail(result):
            continue
        # Avoid a doubled group prefix when the scenario name already starts with
        # its group (e.g. group "se3", name "se3_combined" -> "se3_combined", not
        # "se3__se3_combined").
        clean_name = result.name.replace("/", "_")
        tag = clean_name if clean_name.startswith(result.group) else f"{result.group}__{clean_name}"
        report_lines.append(f"### {result.group} / {result.name}\n")
        figures = [
            plots.plot_xyz_tracking(
                result.nominal_trace, result.residual_trace,
                plots_dir / f"xyz__{tag}.png", title=result.name,
            ),
        ]
        # The unreachable position-error trace is dominated by the unavoidable
        # out-of-reach excursion, so its xyz tracking plot tells the story better;
        # skip the position-error plot there.
        if result.group != "unreachable":
            figures.append(
                plots.plot_pos_error(
                    result.nominal_trace, result.residual_trace,
                    plots_dir / f"poserr__{tag}.png", title=result.name,
                )
            )
        for p in figures:
            report_lines.append(f"![{p.name}](plots/{p.name})")
        report_lines.append("")

    report_path = results_dir / "report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote {report_path}")
    print(f"Plots in {plots_dir}")


if __name__ == "__main__":
    main()
