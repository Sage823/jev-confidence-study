"""Select the pre-frozen reduced Qwen comparison from the full Laya protocol."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from jevstudy.prepare import validate_items
from jevstudy.schema import read_jsonl, write_jsonl


DOMAINS = ("sciq", "hellaswag", "medmcqa", "strategyqa", "mmlu")


def select(items: list[dict], *, calibration_per_domain: int = 20,
           canonical_per_domain: int = 20, reversed_per_domain: int = 5,
           sampling_calibration_per_domain: int = 10,
           sampling_reversed_per_domain: int = 1, selection_seed: int | None = None):
    def selection_order(row):
        item_id = row["item_id"]
        return item_id if selection_seed is None else (random.Random(f"{selection_seed}:{item_id}").random(), item_id)

    core, sampling = [], []
    for domain in DOMAINS:
        rows = [row for row in items if row["domain"] == domain]
        calibration = sorted(
            (row for row in rows if row["split"] == "calibration"),
            key=selection_order)[:calibration_per_domain]
        reversed_rows = sorted(
            (row for row in rows if row["split"] == "test"
             and row["condition_id"] == "reversed_order"),
            key=selection_order)[:reversed_per_domain]
        paired_ids = {row["item_id"] for row in reversed_rows}
        canonical = [row for row in rows if row["split"] == "test"
                     and row["condition_id"] == "canonical_order"]
        paired = sorted((row for row in canonical if row["item_id"] in paired_ids),
                        key=selection_order)
        remaining = sorted(
            (row for row in canonical if row["item_id"] not in paired_ids),
            key=selection_order)
        canonical_selected = paired + remaining[:canonical_per_domain - len(paired)]
        core.extend(calibration + canonical_selected + reversed_rows)
        sampling_paired_ids = {
            row["item_id"] for row in reversed_rows[:sampling_reversed_per_domain]}
        sampling.extend(
            calibration[:sampling_calibration_per_domain]
            + [row for row in paired if row["item_id"] in sampling_paired_ids]
            + reversed_rows[:sampling_reversed_per_domain])
    core.sort(key=lambda row: (row["domain"], row["item_id"], row["condition_id"]))
    sampling.sort(key=lambda row: (row["domain"], row["item_id"], row["condition_id"]))
    validate_items(core)
    validate_items(sampling)
    expected_core = len(DOMAINS) * (calibration_per_domain + canonical_per_domain + reversed_per_domain)
    expected_sampling = len(DOMAINS) * (sampling_calibration_per_domain + 2 * sampling_reversed_per_domain)
    if len(core) != expected_core or len(sampling) != expected_sampling:
        raise ValueError(f"unexpected subset sizes: core={len(core)}, sampling={len(sampling)}")
    return core, sampling


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/frozen/all/items.jsonl"))
    parser.add_argument("--out", type=Path)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--pilot", action="store_true", help="select the Qwen3-8B engineering pilot")
    scope.add_argument("--expanded", action="store_true", help="select the expanded paired comparison")
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    if args.pilot:
        core, sampling = select(rows, calibration_per_domain=4, canonical_per_domain=4,
                                reversed_per_domain=2, sampling_calibration_per_domain=0)
        default_out = "data/qwen8-pilot"
    elif args.expanded:
        core, sampling = select(rows, calibration_per_domain=40, canonical_per_domain=100,
                                reversed_per_domain=20, sampling_reversed_per_domain=5, selection_seed=4901)
        default_out = "data/qwen8-expanded"
    else:
        core, sampling = select(rows)
        default_out = "data/qwen-reduced"
    args.out = args.out or Path(default_out)
    write_jsonl(args.out / "core-items.jsonl", core)
    write_jsonl(args.out / "sampling-items.jsonl", sampling)
    write_jsonl(args.out / "sampling-id-index.jsonl",
                [{"item_id": row["item_id"], "condition_id": row["condition_id"]}
                 for row in sampling])
    print(f"Wrote {len(core)} core records and {len(sampling)} sampling records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
