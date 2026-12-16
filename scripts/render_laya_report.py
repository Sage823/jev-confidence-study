"""Render a compact, auditable Laya study report from analyze JSON.

Generated outputs are study artifacts and should live in the Git-ignored
experiments/ directory. The source report itself remains the primary record.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


def _number(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:.6g}"
    return str(value)


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _number(row.get(field)) for field in fields})


def _markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    lines = [
        "| " + " | ".join(fields) + " |",
        "|" + "|".join("---" for _ in fields) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_number(row.get(field)) for field in fields) + " |")
    return "\n".join(lines)


def _canonical_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for group in report["groups"]:
        if group["condition_id"] != "canonical_order":
            continue
        row = {key: group[key] for key in (
            "model_id", "domain", "n_test", "accuracy",
            "multiclass_brier", "multiclass_nll")}
        for signal_name, short in (
            ("native_probability", "native"), ("entropy_confidence", "entropy")):
            signal = group["signals"].get(signal_name, {})
            row.update({
                f"{short}_missing": signal.get("n_missing"),
                f"{short}_binary_brier": signal.get("binary_brier"),
                f"{short}_auroc": signal.get("auroc_correct_positive"),
                f"{short}_aurc": signal.get("aurc_lower_is_better"),
                f"{short}_aurc_improvement": signal.get("aurc_improvement_over_random"),
                f"{short}_risk_at_80": signal.get("risk_at_80pct_coverage"),
                f"{short}_ece_equal_width_10": signal.get("ece", {}).get("equal_width_10"),
            })
        rows.append(row)
    return sorted(rows, key=lambda row: row["domain"])


def _transfer_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for group in report["groups"]:
        if group["condition_id"] != "canonical_order":
            continue
        base = {"model_id": group["model_id"], "domain": group["domain"]}
        distribution = group["distribution_calibration"]
        for mode in ("in_domain", "cross_domain", "joint"):
            estimate = distribution.get(mode, {})
            rows.append({
                **base, "family": "distribution", "signal": "temperature",
                "mode": mode, "status": estimate.get("status", "ok"),
                "n_calibration": estimate.get("n_calibration"),
                "temperature": estimate.get("temperature"),
                "multiclass_brier": estimate.get("held_out_multiclass_brier"),
                "multiclass_nll": estimate.get("held_out_multiclass_nll"),
                "binary_brier": None, "auroc": None, "aurc": None,
            })
        for signal_name in ("native_probability", "entropy_confidence"):
            fits = group["signals"][signal_name]["calibration"]
            for mode in ("in_domain", "cross_domain", "joint"):
                estimate = fits.get(mode, {})
                rows.append({
                    **base, "family": "scalar", "signal": signal_name,
                    "mode": mode, "status": estimate.get("status", "ok"),
                    "n_calibration": estimate.get("n_calibration"),
                    "temperature": None,
                    "multiclass_brier": None, "multiclass_nll": None,
                    "binary_brier": estimate.get("binary_brier"),
                    "auroc": estimate.get("auroc_correct_positive"),
                    "aurc": estimate.get("aurc_lower_is_better"),
                })
    return sorted(rows, key=lambda row: (row["domain"], row["family"], row["signal"], row["mode"]))


def _bootstrap_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for group in report["groups"]:
        if group["condition_id"] != "canonical_order":
            continue
        group_ci = group.get("bootstrap_95pct", {}).get("ci_95_percentile", {})
        for metric, interval in group_ci.items():
            rows.append({
                "model_id": group["model_id"], "domain": group["domain"], "kind": "group", "name": metric,
                "estimate": group.get(metric),
                "ci_low": interval[0] if interval else None,
                "ci_high": interval[1] if interval else None,
            })
        for signal_name in ("native_probability", "entropy_confidence"):
            signal = group["signals"][signal_name]
            for metric, interval in signal.get("bootstrap_95pct", {}).get(
                    "ci_95_percentile", {}).items():
                estimate_key = {
                    "auroc": "auroc_correct_positive",
                    "aurc": "aurc_lower_is_better",
                    "risk_at_80pct_coverage": "risk_at_80pct_coverage",
                    "ece_equal_width_10": None,
                }.get(metric, metric)
                if metric == "ece_equal_width_10":
                    estimate = signal.get("ece", {}).get("equal_width_10")
                else:
                    estimate = signal.get(estimate_key)
                rows.append({
                    "model_id": group["model_id"], "domain": group["domain"], "kind": "signal",
                    "name": f"{signal_name}:{metric}", "estimate": estimate,
                    "ci_low": interval[0] if interval else None,
                    "ci_high": interval[1] if interval else None,
                })
    return rows


def _write_figures(report: dict[str, Any], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("install the optional plotting dependency: pip install matplotlib") from exc

    groups = sorted(
        (group for group in report["groups"] if group["condition_id"] == "canonical_order"),
        key=lambda group: group["domain"])
    figure, axes = plt.subplots(
        len(groups), 1, figsize=(7, max(3, 2.25 * len(groups))), constrained_layout=True)
    if len(groups) == 1:
        axes = [axes]
    for axis, group in zip(axes, groups):
        reliability = group["signals"]["native_probability"]["reliability_equal_width_10"]
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="perfect")
        axis.plot([point["mean_confidence"] for point in reliability],
                  [point["accuracy"] for point in reliability], marker="o", label="observed")
        axis.set_title(f"{group['domain']} · {group['model_id']}")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xlabel("mean confidence")
        axis.set_ylabel("accuracy")
        axis.grid(alpha=.2)
    axes[0].legend(loc="upper left")
    figure.suptitle("Raw native-probability reliability (canonical order)")
    figure.savefig(output_dir / "reliability-native.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(
        len(groups), 1, figsize=(7, max(3, 2.25 * len(groups))), constrained_layout=True)
    if len(groups) == 1:
        axes = [axes]
    for axis, group in zip(axes, groups):
        for signal_name, label in (
            ("native_probability", "native probability"),
            ("entropy_confidence", "entropy confidence"),
        ):
            points = group["signals"][signal_name]["risk_coverage"]
            axis.plot([point["coverage"] for point in points],
                      [point["risk"] for point in points], label=label)
        axis.set_title(f"{group['domain']} · {group['model_id']}")
        axis.set_xlabel("coverage")
        axis.set_ylabel("selective risk")
        axis.grid(alpha=.2)
    axes[0].legend(loc="upper right")
    figure.suptitle("Raw risk-coverage curves (canonical order)")
    figure.savefig(output_dir / "risk-coverage.png", dpi=160)
    plt.close(figure)


def render(report_path: Path, output_dir: Path, *, figures: bool) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    canonical = _canonical_rows(report)
    transfer = _transfer_rows(report)
    bootstrap = _bootstrap_rows(report)
    order = []
    for row in report["order_stability"]:
        intervals = row.get("bootstrap_95pct", {}).get("ci_95_percentile", {})
        order.append({
            **row,
            "agreement_ci_low": intervals.get(
                "canonical_vs_reversed_agreement", [None, None])[0],
            "agreement_ci_high": intervals.get(
                "canonical_vs_reversed_agreement", [None, None])[1],
            "probability_change_ci_low": intervals.get(
                "mean_abs_fixed_option_probability_change", [None, None])[0],
            "probability_change_ci_high": intervals.get(
                "mean_abs_fixed_option_probability_change", [None, None])[1],
            "accuracy_delta_ci_low": intervals.get(
                "canonical_minus_reversed_accuracy", [None, None])[0],
            "accuracy_delta_ci_high": intervals.get(
                "canonical_minus_reversed_accuracy", [None, None])[1],
        })

    main_fields = list(canonical[0]) if canonical else []
    _write_csv(output_dir / "canonical-main.csv", canonical, main_fields)
    _write_csv(output_dir / "calibration-transfer.csv", transfer, [
        "model_id", "domain", "family", "signal", "mode", "status", "n_calibration",
        "temperature", "multiclass_brier", "multiclass_nll", "binary_brier", "auroc", "aurc",
    ])
    _write_csv(output_dir / "bootstrap-95.csv", bootstrap, [
        "model_id", "domain", "kind", "name", "estimate", "ci_low", "ci_high"])
    _write_csv(output_dir / "order-stability.csv", order, [
        "model_id", "domain", "n_paired_test_items",
        "canonical_vs_reversed_agreement",
        "agreement_ci_low", "agreement_ci_high",
        "mean_abs_fixed_option_probability_change",
        "probability_change_ci_low", "probability_change_ci_high",
        "canonical_minus_reversed_accuracy",
        "accuracy_delta_ci_low", "accuracy_delta_ci_high"])

    summary = [
        "# Confidence study tables",
        "",
        f"Source kind: `{report['source_kind']}`",
        "",
        "## Canonical-order main results",
        "",
        _markdown_table(canonical, [
            "model_id", "domain", "n_test", "accuracy", "multiclass_brier", "multiclass_nll",
            "native_binary_brier", "native_auroc", "native_aurc",
            "native_aurc_improvement", "native_risk_at_80",
            "entropy_auroc", "entropy_aurc", "entropy_aurc_improvement",
        ]),
        "",
        "## Canonical-versus-reversed order",
        "",
        _markdown_table(report["order_stability"], [
            "model_id", "domain", "n_paired_test_items", "canonical_vs_reversed_agreement",
            "mean_abs_fixed_option_probability_change",
            "canonical_minus_reversed_accuracy",
        ]),
        "",
        "All intervals and secondary calibration-transfer results are in the adjacent CSV files.",
        "",
    ]
    (output_dir / "TABLES.md").write_text("\n".join(summary), encoding="utf-8")
    if figures:
        _write_figures(report, output_dir)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    render(args.report, args.out, figures=args.figures)
    print(f"Wrote compact tables and figures to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
