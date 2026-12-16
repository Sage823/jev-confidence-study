"""Summarize local Qwen engineering checks from preserved prediction records."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from jevstudy.adapters.qwen_local import parse_final_choice
from jevstudy.schema import read_jsonl, validate_records


def summarize(rows: list[dict], sample_token_cap: int) -> dict:
    greedy = [row for row in rows if "greedy_raw" in row]
    self_reports = [row for row in rows if "self_report_raw" in row]
    samples = [row for row in rows if "sampled_answer_keys" in row]
    traces = [sample for row in samples for sample in row["sampled_answer_keys"]]
    invalid_at_cap = sum(key is None and usage["output_tokens"] == sample_token_cap
                         for row in samples for key, usage in zip(row["sampled_answer_keys"], row["sample_token_usage"]))
    bold_recoveries = 0
    for row in samples:
        for key, trace in zip(row["sampled_answer_keys"], row["sampled_raw_traces"]):
            if key is None:
                plain = re.sub(r"(\bFINAL\s*:\s*)\*\*([A-Z])\*\*", r"\1\2", trace, flags=re.IGNORECASE)
                bold_recoveries += parse_final_choice(plain, row["option_order"]) is not None
    return {
        "records": len(rows),
        "greedy_attempts": len(greedy),
        "greedy_parsed": sum(row["greedy_answer_key"] is not None for row in greedy),
        "greedy_agrees_with_fixed": sum(row["greedy_answer_key"] == row["answer_key"] for row in greedy),
        "self_report_attempts": len(self_reports),
        "self_report_parsed": sum("self_report_probability" in row for row in self_reports),
        "sampled_records": len(samples),
        "sample_attempts": len(traces),
        "samples_parsed": sum(sample is not None for sample in traces),
        "invalid_samples_at_cap": invalid_at_cap,
        "invalid_samples_below_cap": traces.count(None) - invalid_at_cap,
        "additional_parsed_with_markdown_normalization": bold_recoveries,
        "complete_sample_sequences": sum(all(key is not None for key in row["sampled_answer_keys"])
                                         for row in samples),
        "total_input_tokens": sum(row["input_tokens"] for row in rows),
        "total_output_tokens": sum(row["output_tokens"] for row in rows),
        "inference_seconds": round(sum(row["latency_ms"] for row in rows) / 1000, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    rows = read_jsonl(args.run / "predictions.jsonl")
    validate_records(rows)
    metadata = json.loads((args.run / "run_metadata.json").read_text(encoding="utf-8"))
    sample_token_cap = metadata["configuration"]["max_sample_tokens"]
    result = {**summarize(rows, sample_token_cap), "sample_token_cap": sample_token_cap,
              "requested_count": metadata["requested_count"],
              "failure_count": metadata["failure_count"], "by_domain": {
                  domain: summarize([row for row in rows if row["domain"] == domain], sample_token_cap)
                  for domain in sorted({row["domain"] for row in rows})}}
    if args.repeat:
        repeat = read_jsonl(args.repeat / "predictions.jsonl")
        validate_records(repeat)
        originals = {(row["item_id"], row["condition_id"]): row for row in rows}
        paired = [(originals[(row["item_id"], row["condition_id"])], row) for row in repeat]
        if any(a["protocol_hash"] != b["protocol_hash"] or a["option_order"] != b["option_order"] for a, b in paired):
            raise ValueError("repeat run must use the original model, prompts, seeds, and frozen option order")
        fields = ("answer_key", "raw_option_logits", "option_probabilities", "greedy_raw", "self_report_raw",
                  "sample_seeds", "sampled_raw_traces", "sampled_answer_keys")
        result["repeat"] = {"records": len(paired), "exact_matches": {
            field: sum(a[field] == b[field] for a, b in paired if field in a and field in b)
            for field in fields}, "applicable_records": {
            field: sum(field in a and field in b for a, b in paired) for field in fields}}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
