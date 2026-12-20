"""Regenerate the original-order, calibration and reversed fixed predictions.

Single sequential writer per model. A retry resumes at the first missing record.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from jevstudy.adapters.jev_api import run_one
from jevstudy.adapters.qwen_local import TransformersQwenEngine, run_one_qwen
from jevstudy.prepare import validate_items
from jevstudy.schema import read_jsonl, validate_records


def main():
    config = json.loads(Path("configs/study.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=config["models"])
    args = parser.parse_args()
    model = args.model
    spec = config["models"][model]
    frozen = Path("data/frozen/all/items.jsonl")
    if hashlib.sha256(frozen.read_bytes()).hexdigest() != config["frozen_sha256"]:
        raise ValueError("Frozen input mismatch. Check dataset snapshots, order and seed before inference.")
    items = read_jsonl(frozen)
    validate_items(items)
    dest = Path("runs") / (model + "-full")
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "predictions.jsonl"
    saved = read_jsonl(file) if file.exists() else []
    revision = spec.get("revision", spec["model_id"])
    if saved:
        validate_records(saved)
        if len(saved) > len(items) or any(
            r["model_revision"] != revision or any(r[k] != item[k] for k in
                ("item_id", "condition_id", "gold_key", "option_order", "question", "options"))
            for r, item in zip(saved, items)
        ):
            raise ValueError("Existing run does not match this model and input")
    if len(saved) == len(items):
        print(model, "already complete")
        return
    if model == "jev":
        if not os.environ.get("TYPESAFE_API_KEY"):
            raise SystemExit("Provide TYPESAFE_API_KEY through the environment. No request was sent.")
    else:
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise SystemExit("The reported protocol requires BF16-capable CUDA GPUs.")
        engine = TransformersQwenEngine(spec["model_id"], revision)
    start = time.monotonic()
    with file.open("a", encoding="utf8", newline="\n") as output:
        for i, item in enumerate(items[len(saved):], len(saved)+1):
            if model == "jev":
                row = run_one(item, spec["model_id"], dest.name)
                if row["model_revision"] != revision:
                    raise RuntimeError("Provider returned a different model version")
                row["cost_usd"] = row["input_tokens"] * spec["usd_per_million_input"] / 1e6
            else:
                row = run_one_qwen(item, engine, dest.name, sample_count=0,
                                   self_report=True, seed=config["seed"])
            validate_records([row])
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            output.flush()
            if i % 100 == 0:
                print(model, i, "records,", round(time.monotonic()-start, 1), "seconds", flush=True)
    validate_records(read_jsonl(file))


if __name__ == "__main__":
    main()
