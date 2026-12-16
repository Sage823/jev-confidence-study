"""Run the reduced Qwen3-4B-Instruct study through a local Ollama checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jevstudy.adapters.qwen_local import (
    choice_prompt,
    majority_vote,
    parse_final_choice,
    parse_probability,
)
from jevstudy.prepare import validate_items
from jevstudy.schema import read_jsonl, validate_records, write_jsonl
from jevstudy.signals import extract_signals


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _post(url: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    request = urllib.request.Request(
        url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        value = json.loads(response.read().decode("utf-8"))
    if "error" in value:
        raise RuntimeError(str(value["error"]))
    return value


def _chat(base_url: str, model: str, prompt: str, options: dict[str, Any], *,
          top_logprobs: int = 0, timeout: int = 180) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": options,
    }
    if top_logprobs:
        payload.update({"logprobs": True, "top_logprobs": top_logprobs})
    return _post(f"{base_url}/api/chat", payload, timeout)


def _score(item: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    keys = list(item["option_order"])
    candidates = response.get("logprobs", [])
    if not candidates:
        raise ValueError("Ollama response did not include logprobs")
    available = {entry["token"]: float(entry["logprob"])
                 for entry in candidates[0].get("top_logprobs", [])}
    missing = [key for key in keys if key not in available]
    if missing:
        raise ValueError(f"top_logprobs missing option keys: {missing}")
    logprobs = {key: available[key] for key in keys}
    peak = max(logprobs.values())
    values = {key: math.exp(value - peak) for key, value in logprobs.items()}
    total = sum(values.values())
    return {"logprobs": logprobs,
            "probabilities": {key: value / total for key, value in values.items()}}


def _parse_sample_choice(text: str, keys: list[str]) -> str | None:
    final = parse_final_choice(text, keys)
    if final is not None:
        return final
    stripped = text.strip()
    for key in sorted(keys, key=len, reverse=True):
        if re.match(rf"^{re.escape(key)}(?:\b|[.):])", stripped, flags=re.IGNORECASE):
            return key
    return None


def _run(args: argparse.Namespace) -> dict[str, Any]:
    items = read_jsonl(args.input)
    validate_items(items)
    if args.limit:
        items = items[:args.limit]
    sampling_ids = {
        (row["item_id"], row["condition_id"])
        for row in read_jsonl(args.sampling_input)
    }
    run_id = f"run-{int(time.time())}"

    def score_one(item):
        start = time.perf_counter()
        response = _chat(
            args.base_url, args.model, choice_prompt(item),
            {"temperature": 0, "num_predict": 1, "seed": args.seed},
            top_logprobs=20, timeout=args.timeout)
        return {**_score(item, response), "response": response,
                "latency_ms": (time.perf_counter() - start) * 1000}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        scored = list(pool.map(score_one, items))
    print(f"Completed option scoring for {len(items)} records", flush=True)
    answers = [max(item["option_order"],
                   key=lambda key: result["probabilities"][key])
               for item, result in zip(items, scored)]

    def report_one(pair):
        item, answer = pair
        prompt = choice_prompt(
            item,
            f"A separate answer is fixed as {answer}. Estimate the probability that this "
            "answer is correct. Output only a decimal between 0 and 1.")
        start = time.perf_counter()
        response = _chat(
            args.base_url, args.model, prompt,
            {"temperature": 0, "num_predict": 8, "seed": args.seed},
            timeout=args.timeout)
        return response, (time.perf_counter() - start) * 1000

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        reported = list(pool.map(report_one, zip(items, answers)))
    print(f"Completed self-report for {len(items)} records", flush=True)

    sample_indices = [
        index for index, item in enumerate(items)
        if (item["item_id"], item["condition_id"]) in sampling_ids
    ]

    def sample_one(task):
        index, sample_number = task
        item = items[index]
        seed = int(hashlib.sha256(
            f"{args.seed}:{item['item_id']}:{item['condition_id']}:{sample_number}".encode()
        ).hexdigest()[:8], 16)
        prompt = choice_prompt(
            item, "Choose the best option. Output only FINAL: <option letter>.")
        start = time.perf_counter()
        response = _chat(
            args.base_url, args.model, prompt,
            {"temperature": .6, "top_p": .95, "top_k": 20,
             "num_predict": args.max_sample_tokens, "seed": seed},
            timeout=args.timeout)
        return index, sample_number, response["message"]["content"], response, (
            time.perf_counter() - start) * 1000

    tasks = [(index, sample_number) for index in sample_indices
             for sample_number in range(args.samples)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        sampled = list(pool.map(sample_one, tasks))
    print(f"Completed {len(tasks)} sampled generations", flush=True)
    samples_by_index: dict[int, list[tuple[int, str, dict[str, Any], float]]] = {
        index: [] for index in sample_indices}
    for index, sample_number, text, response, latency in sampled:
        samples_by_index[index].append((sample_number, text, response, latency))
    for values in samples_by_index.values():
        values.sort(key=lambda entry: entry[0])

    records = []
    for index, (item, answer, score, (report_response, report_latency)) in enumerate(
            zip(items, answers, scored, reported)):
        keys = list(item["option_order"])
        report_text = report_response["message"]["content"]
        usage = score["response"]
        record: dict[str, Any] = {
            "run_id": run_id,
            "source_kind": "model_output",
            "source": item.get("source", {}),
            "item_id": item["item_id"],
            "domain": item["domain"],
            "split": item["split"],
            "question": item["question"],
            "options": item["options"],
            "gold_key": item["gold_key"],
            "model_id": "ollama:qwen3:4b-instruct",
            "model_revision": args.model_digest or args.model,
            "condition_id": item["condition_id"],
            "option_order": keys,
            "answer_key": answer,
            "raw_option_logprobs": score["logprobs"],
            "option_probabilities": score["probabilities"],
            "raw_response": {
                "scoring_logprobs": score["response"].get("logprobs", []),
                "self_report": report_text,
                "quantization": "Q4_K_M",
            },
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "latency_ms": score["latency_ms"] + report_latency,
            "input_tokens": (score["response"].get("prompt_eval_count") or 0)
                            + (report_response.get("prompt_eval_count") or 0),
            "output_tokens": (score["response"].get("eval_count") or 0)
                             + (report_response.get("eval_count") or 0),
            "self_report_raw": report_text,
        }
        parsed_report = parse_probability(report_text)
        if parsed_report is None:
            record["self_report_error"] = "invalid probability output"
        else:
            record["self_report_probability"] = parsed_report
        if index in samples_by_index:
            values = samples_by_index[index]
            raw = [entry[1] for entry in values]
            parsed = [_parse_sample_choice(text, keys) for text in raw]
            record["sampled_answer_keys"] = parsed
            record["sampled_raw_traces"] = raw
            record["sample_token_usage"] = [
                {"input_tokens": entry[2].get("prompt_eval_count") or 0,
                 "output_tokens": entry[2].get("eval_count") or 0}
                for entry in values]
            record["majority_vote_answers"] = {
                str(budget): majority_vote(parsed[:budget], keys)
                for budget in (5, 10, 20)}
            record["input_tokens"] += sum(
                entry["input_tokens"] for entry in record["sample_token_usage"])
            record["output_tokens"] += sum(
                entry["output_tokens"] for entry in record["sample_token_usage"])
        record["signals"] = extract_signals(record)
        record["correct"] = int(answer == item["gold_key"])
        record["protocol_hash"] = _digest({
            "model": args.model, "model_digest": args.model_digest,
            "item_id": item["item_id"], "condition_id": item["condition_id"],
            "samples": args.samples if index in samples_by_index else 0,
            "seed": args.seed})
        records.append(record)
    validate_records(records)

    args.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.out / "predictions.jsonl", records)
    metadata = {
        "run_id": run_id, "model": args.model, "model_digest": args.model_digest,
        "quantization": "Q4_K_M", "endpoint": args.base_url,
        "configuration": {"samples": args.samples, "seed": args.seed,
                          "max_sample_tokens": args.max_sample_tokens,
                          "workers": args.workers},
        "requested_count": len(items), "sampling_count": len(sample_indices),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "sampling_input_sha256": hashlib.sha256(
            args.sampling_input.read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256(
            (args.out / "predictions.jsonl").read_bytes()).hexdigest(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "failure_count": 0,
    }
    (args.out / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sampling-input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:11435")
    parser.add_argument("--model", default="qwen3:4b-instruct")
    parser.add_argument("--model-digest", default="0edcdef34593")
    parser.add_argument("--seed", type=int, default=4901)
    parser.add_argument("--samples", type=int, choices=(5, 10, 20), default=20)
    parser.add_argument("--max-sample-tokens", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    result = _run(args)
    print(f"Finished: {result['requested_count']} records; "
          f"{result['sampling_count']} with {args.samples} samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
