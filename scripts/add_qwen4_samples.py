"""Add sampled-answer consistency to saved Qwen3-4B core predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from jevstudy.adapters.qwen_local import choice_prompt, majority_vote
from jevstudy.schema import read_jsonl, validate_records, write_jsonl
from jevstudy.signals import extract_signals
from run_qwen4_ollama import _chat, _parse_sample_choice


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--sampling-input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:11435")
    parser.add_argument("--model", default="qwen3:4b-instruct")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=4901)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=8)
    args = parser.parse_args()

    records = read_jsonl(args.run / "predictions.jsonl")
    sampling_ids = {
        (row["item_id"], row["condition_id"])
        for row in read_jsonl(args.sampling_input)
    }
    indices = [index for index, row in enumerate(records)
               if (row["item_id"], row["condition_id"]) in sampling_ids]
    tasks = [(index, number) for index in indices for number in range(args.samples)]

    def one(task):
        index, number = task
        row = records[index]
        seed = int(hashlib.sha256(
            f"{args.seed}:{row['item_id']}:{row['condition_id']}:{number}".encode()
        ).hexdigest()[:8], 16)
        prompt = choice_prompt(
            {"question": row["question"], "options": row["options"],
             "option_order": row["option_order"]},
            "Choose the best option. Output only FINAL: <option letter>.")
        start = time.perf_counter()
        response = _chat(
            args.base_url, args.model, prompt,
            {"temperature": .6, "top_p": .95, "top_k": 20,
             "num_predict": args.max_tokens, "seed": seed})
        return index, number, response["message"]["content"], response, (
            time.perf_counter() - start) * 1000

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(one, tasks))
    print(f"Completed {len(results)} sampled generations", flush=True)
    by_index = {index: [] for index in indices}
    for index, number, text, response, latency in results:
        by_index[index].append((number, text, response, latency))
    for values in by_index.values():
        values.sort(key=lambda entry: entry[0])

    for index, values in by_index.items():
        row = records[index]
        keys = list(row["option_order"])
        raw = [entry[1] for entry in values]
        parsed = [_parse_sample_choice(text, keys) for text in raw]
        row["sampled_answer_keys"] = parsed
        row["sampled_raw_traces"] = raw
        row["sample_token_usage"] = [
            {"input_tokens": entry[2].get("prompt_eval_count") or 0,
             "output_tokens": entry[2].get("eval_count") or 0}
            for entry in values]
        row["majority_vote_answers"] = {
            str(budget): majority_vote(parsed[:budget], keys)
            for budget in (5, 10, 20)}
        row["input_tokens"] += sum(
            item["input_tokens"] for item in row["sample_token_usage"])
        row["output_tokens"] += sum(
            item["output_tokens"] for item in row["sample_token_usage"])
        row["latency_ms"] += sum(entry[3] for entry in values)
        row["signals"] = extract_signals(row)
        row["protocol_hash"] = hashlib.sha256(
            f"{row['protocol_hash']}:samples-{args.samples}:seed-{args.seed}".encode()
        ).hexdigest()

    validate_records(records)
    args.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.out / "predictions.jsonl", records)
    metadata = json.loads((args.run / "run_metadata.json").read_text(encoding="utf-8"))
    metadata.update({
        "sampling_count": len(indices),
        "samples_per_sampling_item": args.samples,
        "sampled_generations": len(results),
        "predictions_sha256": hashlib.sha256(
            (args.out / "predictions.jsonl").read_bytes()).hexdigest(),
    })
    (args.out / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Updated {len(indices)} rows in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
