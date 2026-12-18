from pathlib import Path
import json, hashlib, sys, csv, re
from collections import Counter
from jevstudy.schema import read_jsonl, validate_records, write_jsonl
from jevstudy.adapters.qwen_local import parse_final_choice, majority_vote
from jevstudy.signals import extract_signals

data = Path("data/large/items.jsonl")
items = read_jsonl(data)
assert len(items) == 1500
digest = hashlib.sha256(data.read_bytes()).hexdigest()
root = Path("runs/large")
out = Path("experiments/large")


def dump(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(p)


progress = {}
for name in ("q8", "q32"):
    path = root / name
    workers = list(path.glob("worker*.json"))
    if not workers:
        continue
    conf = json.loads(workers[0].read_text())
    assert conf["input_sha256"] == digest and all(
        json.loads(w.read_text()) == conf for w in workers
    )
    m = {
        x["item_id"]: x
        for x in read_jsonl(f"runs/{name}-full/predictions.jsonl")
        if x["condition_id"] == "canonical_order"
    }
    samples = {}
    counts = Counter()
    coverage = Counter()
    for f in path.glob("????-??.json"):
        i, j = map(int, f.stem.split("-"))
        x = items[i]
        b = json.loads(f.read_text())
        assert (
            j < 20
            and b["index"] == j
            and b["item_id"] == x["item_id"]
            and b["model"] == name
        )
        assert (
            b["condition_id"] == "canonical_order"
            and b["fixed"] == m[x["item_id"]]["answer_key"]
        )
        assert b["revision"] == conf["revision"] == m[x["item_id"]]["model_revision"]
        assert (
            b["seed"]
            == int(
                hashlib.sha256(("4901:" + x["item_id"]).encode()).hexdigest()[:8], 16
            )
            + j
        )
        raw = b["raw"]
        assert b["strict"] == parse_final_choice(raw, x["option_order"])
        plain = re.sub(r"(\bFINAL\s*:\s*)\*\*([A-Z])\*\*", r"\1\2", raw, flags=re.I)
        assert b["normalized"] == (
            b["strict"] or parse_final_choice(plain, x["option_order"])
        )
        counts["generated"] += 1
        counts["truncated"] += int(b["finish"] == "length")
        counts["strict"] += int(bool(b["strict"]))
        counts["normalized"] += int(bool(b["normalized"]))
        counts["tokens"] += b["tokens"]
        samples[i, j] = b
    for i, x in enumerate(items):
        for n in (5, 10, 20):
            if all((i, j) in samples for j in range(n)):
                coverage[f"{x['split']}_{n}_received"] += 1
                for mode in ("strict", "normalized"):
                    coverage[f"{x['split']}_{n}_{mode}"] += int(
                        all(samples[i, j][mode] for j in range(n))
                    )
    progress[name] = dict(counts=counts, coverage=coverage)
    print(name, counts, flush=True)
    if len(samples) != 30000:
        continue
    for mode in ("strict", "normalized"):
        target = root / f"{name}-{mode}"
        if (target / "complete.json").exists():
            continue
        rows = []
        for i, x in enumerate(items):
            r = dict(m[x["item_id"]])
            a = [samples[i, j] for j in range(20)]
            vals = [b[mode] for b in a]
            r["sampled_answer_keys"] = vals
            r["sample_seeds"] = [b["seed"] for b in a]
            r["sample_token_usage"] = [
                dict(input_tokens=b["input_tokens"], output_tokens=b["tokens"])
                for b in a
            ]
            r["sample_finish"] = [b["finish"] for b in a]
            r["sampling_source"] = f"runs/large/{name}/{i:04}-NN.json"
            r["sampling_config"] = conf
            r["parser"] = mode
            r["majority_vote_answers"] = {
                str(n): majority_vote(vals[:n], r["option_order"]) for n in (5, 10, 20)
            }
            r["signals"] = extract_signals(r)
            r["signals"].pop("sample_consistency", None)
            for n in (5, 10, 20):
                r["signal_token_usage"][f"sample_consistency_{n}"] = dict(
                    input_tokens=sum(b["input_tokens"] for b in a[:n]),
                    output_tokens=sum(b["tokens"] for b in a[:n]),
                )
            r["input_tokens"] += sum(b["input_tokens"] for b in a)
            r["output_tokens"] += sum(b["tokens"] for b in a)
            r["fixed_latency_ms"] = r.pop("latency_ms", None)
            r["latency_ms"] = None
            rows.append(r)
        validate_records(rows)
        write_jsonl(target / "predictions.jsonl", rows)
        dump(target / "complete.json", progress[name])
dump(out / "progress.json", progress)
