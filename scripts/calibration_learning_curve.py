"""Evaluate calibration-sample-size sensitivity on frozen canonical predictions."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from jevstudy.calibration import (
    apply_scalar_logistic,
    apply_temperature,
    fit_scalar_logistic,
    fit_temperature,
    threshold_for_coverage,
)
from jevstudy.metrics import accuracy, auroc, brier_multiclass, nll


def _binary_brier(rows: list[dict[str, Any]], scores: list[float]) -> float:
    labels = [int(row["answer_key"] == row["gold_key"]) for row in rows]
    return sum((score - label) ** 2 for score, label in zip(scores, labels)) / len(rows)


def run(rows: list[dict[str, Any]], *, seed: int) -> list[dict[str, Any]]:
    by_split: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["condition_id"] == "canonical_order":
            by_split[(row["domain"], row["split"])].append(row)

    results = []
    for domain in sorted({key[0] for key in by_split}):
        calibration = sorted(
            by_split[(domain, "calibration")], key=lambda row: row["item_id"])
        random.Random(f"{seed}:{domain}").shuffle(calibration)
        test = sorted(by_split[(domain, "test")], key=lambda row: row["item_id"])
        raw_probabilities = [row["option_probabilities"] for row in test]
        gold = [row["gold_key"] for row in test]
        labels = [int(row["answer_key"] == row["gold_key"]) for row in test]
        for size in (50, 100, 200, 300):
            if size > len(calibration):
                continue
            fit = calibration[:size]
            record: dict[str, Any] = {
                "domain": domain, "calibration_size": size, "seed": seed,
                "raw_multiclass_brier": brier_multiclass(raw_probabilities, gold),
                "raw_multiclass_nll": nll(raw_probabilities, gold),
            }
            try:
                temperature = fit_temperature(fit)
                probabilities = [
                    apply_temperature(row["option_probabilities"], temperature)
                    for row in test
                ]
                record.update({
                    "temperature": temperature,
                    "temperature_multiclass_brier": brier_multiclass(probabilities, gold),
                    "temperature_multiclass_nll": nll(probabilities, gold),
                })
            except ValueError as exc:
                record["temperature_status"] = str(exc)
            for name in ("native_probability", "entropy_confidence"):
                try:
                    parameters = fit_scalar_logistic(fit, name)
                    calibration_scores = [
                        apply_scalar_logistic(float(row["signals"][name]), parameters)
                        for row in fit
                    ]
                    scores = [
                        apply_scalar_logistic(float(row["signals"][name]), parameters)
                        for row in test
                    ]
                    threshold = threshold_for_coverage(calibration_scores, 0.8)
                    selected = [
                        label for score, label in zip(scores, labels) if score >= threshold]
                    record.update({
                        f"{name}_binary_brier": _binary_brier(test, scores),
                        f"{name}_auroc": auroc(scores, labels),
                        f"{name}_calibration_threshold": threshold,
                        f"{name}_test_coverage_at_80": len(selected) / len(scores),
                        f"{name}_risk_at_80": 1 - accuracy(selected),
                    })
                except ValueError as exc:
                    record[f"{name}_status"] = str(exc)
            results.append(record)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=4901)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    results = run(rows, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with args.out.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in results for key in row}))
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {len(results)} calibration-size rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
