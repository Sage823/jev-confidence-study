"""Select the pre-frozen reduced Qwen comparison from the full Laya protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

from jevstudy.prepare import validate_items
from jevstudy.schema import read_jsonl, write_jsonl


DOMAINS = ("sciq", "hellaswag", "medmcqa", "strategyqa", "mmlu")


def select(items: list[dict], *, calibration_per_domain: int = 20,
           canonical_per_domain: int = 20, reversed_per_domain: int = 5,
           sampling_reversed_per_domain: int = 1):
    core, sampling = [], []
    for domain in DOMAINS:
        rows = [row for row in items if row["domain"] == domain]
        calibration = sorted(
            (row for row in rows if row["split"] == "calibration"),
            key=lambda row: row["item_id"])[:calibration_per_domain]
        reversed_rows = sorted(
            (row for row in rows if row["split"] == "test"
             and row["condition_id"] == "reversed_order"),
            key=lambda row: row["item_id"])[:reversed_per_domain]
        paired_ids = {row["item_id"] for row in reversed_rows}
        canonical = [row for row in rows if row["split"] == "test"
                     and row["condition_id"] == "canonical_order"]
        paired = sorted((row for row in canonical if row["item_id"] in paired_ids),
                        key=lambda row: row["item_id"])
        remaining = sorted(
            (row for row in canonical if row["item_id"] not in paired_ids),
            key=lambda row: row["item_id"])
        canonical_selected = paired + remaining[:canonical_per_domain - len(paired)]
        core.extend(calibration + canonical_selected + reversed_rows)
        sampling_paired_ids = {
            row["item_id"] for row in reversed_rows[:sampling_reversed_per_domain]}
        sampling.extend(
            calibration[:10]
            + [row for row in paired if row["item_id"] in sampling_paired_ids]
            + reversed_rows[:sampling_reversed_per_domain])
    core.sort(key=lambda row: (row["domain"], row["item_id"], row["condition_id"]))
    sampling.sort(key=lambda row: (row["domain"], row["item_id"], row["condition_id"]))
    validate_items(core)
    validate_items(sampling)
    if len(core) != 225 or len(sampling) != 60:
        raise ValueError(f"unexpected subset sizes: core={len(core)}, sampling={len(sampling)}")
    return core, sampling


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/frozen/all/items.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/qwen-reduced"))
    args = parser.parse_args()
    core, sampling = select(read_jsonl(args.input))
    write_jsonl(args.out / "core-items.jsonl", core)
    write_jsonl(args.out / "sampling-items.jsonl", sampling)
    write_jsonl(args.out / "sampling-id-index.jsonl",
                [{"item_id": row["item_id"], "condition_id": row["condition_id"]}
                 for row in sampling])
    print(f"Wrote {len(core)} core records and {len(sampling)} sampling records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
