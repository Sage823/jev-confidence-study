"""Export aggregate tables from aligned fixed predictions and normalized vLLM snapshots."""

import csv
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, "src")
from jevstudy.metrics import auroc, risk_coverage
from jevstudy.schema import read_jsonl, validate_records

scores, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
tables = defaultdict(list)
report = json.loads(Path("experiments/three-full/report.json").read_text())
assert report["alignment"] == "complete"
models = ["jev", "q32", "q8"]
canonical = "canonical_order"
core = read_jsonl("data/frozen/all/items.jsonl")
domains = sorted({x["domain"] for x in core})
test = {}
for m in models:
    rows = read_jsonl(f"runs/{m}-full/predictions.jsonl")
    validate_records(rows)
    assert len(rows) == len(core) == 6900
    assert all(
        x[k] == r[k]
        for x, r in zip(core, rows)
        for k in (
            "item_id",
            "domain",
            "split",
            "condition_id",
            "gold_key",
            "option_order",
        )
    )
    name = rows[0]["model_id"]
    test[m] = {
        r["item_id"]: r
        for r in rows
        if r["split"] == "test" and r["condition_id"] == canonical
    }
    assert len(test[m]) == 4500
    for label, a in [("all", rows), ("test", list(test[m].values()))]:
        ms = [r["latency_ms"] for r in a]
        for signal in (
            ["total"] if m == "jev" else ["total", "native_probability", "self_report"]
        ):
            usage = (
                a if signal == "total" else [r["signal_token_usage"][signal] for r in a]
            )
            tables["fixed-usage"].append(
                dict(
                    model=m,
                    split=label,
                    signal=signal,
                    n=len(a),
                    input_tokens=sum(r["input_tokens"] for r in usage),
                    output_tokens=sum(r["output_tokens"] for r in usage),
                    mean_ms=np.mean(ms) if signal == "total" else "",
                    median_ms=np.median(ms) if signal == "total" else "",
                    p95_ms=np.percentile(ms, 95) if signal == "total" else "",
                )
            )
    for d in domains:
        a = [r for r in test[m].values() if r["domain"] == d]
        (g,) = [
            g
            for g in report["groups"]
            if g["domain"] == d
            and g["model_id"] == name
            and g["condition_id"] == canonical
        ]
        assert len(a) == g["n_test"]
        s = g["signals"]["native_probability"]
        threshold = s["raw_calibration_fitted_threshold_80pct"]
        (order,) = [
            v
            for v in report["order_stability"]
            if v["model_id"] == name and v["domain"] == d
        ]
        tables["checks"].append(
            dict(
                model=m,
                domain=d,
                n=len(a),
                **s["ece"],
                coverage=threshold["test_coverage"],
                error=threshold["test_error"],
                agreement=order["canonical_vs_reversed_agreement"],
                accuracy_drop=order["canonical_minus_reversed_accuracy"],
                prob_shift=order["mean_abs_fixed_option_probability_change"],
            )
        )
        tables["thresholds"].append(dict(model=m, domain=d, **threshold))
        for mode in ("in_domain", "cross_domain"):
            v = g["distribution_calibration"][mode]
            tables["temperature"].append(
                dict(
                    model=m,
                    domain=d,
                    fit=mode,
                    T=v["temperature"],
                    brier=v["held_out_multiclass_brier"],
                    nll=v["held_out_multiclass_nll"],
                )
            )
        for b in s["reliability_equal_width_10"]:
            tables["reliability"].append(dict(model=m, domain=d, **b))
        curve = risk_coverage(
            [r["signals"]["native_probability"] for r in a], [r["correct"] for r in a]
        )
        for pct in range(1, 101):
            tables["risk"].append(
                dict(
                    model=m,
                    domain=d,
                    coverage=pct / 100,
                    risk=curve[len(a) * pct // 100 - 1][1],
                )
            )
source = Path("data/large/items.jsonl")
items = read_jsonl(source)
valid = set(test["jev"])
for m in models[1:]:
    with gzip.open(scores / f"{m}-scores.gz") as f:
        snap = json.load(f)
    assert (
        snap["config"]["input_sha256"]
        == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    assert len(snap["rows"]) == len(items) == 1500
    for x, seq in zip(items, snap["rows"]):
        assert len(seq) == 20 and all(seq)
        if x["split"] != "test":
            continue
        i = x["item_id"]
        r = test[m][i]
        if all(v[1] is not None for v in seq):
            for n in (5, 10, 20):
                r["signals"][f"vote_share_{n}"] = (
                    sum(v[1] == r["answer_key"] for v in seq[:n]) / n
                )
    valid = {i for i in valid if "vote_share_20" in test[m][i]["signals"]}
    for n in (5, 10, 20):
        for label in ("test", "all"):
            seqs = [
                seq
                for x, seq in zip(items, snap["rows"])
                if label == "all" or x["split"] == label
            ]
            tables["sampling-usage"].append(
                dict(
                    model=m,
                    split=label,
                    budget=n,
                    attempts=n * len(seqs),
                    output_tokens=sum(v[2] for seq in seqs for v in seq[:n]),
                )
            )
assert len(valid) == 688
for m in models[1:]:
    with gzip.open(scores / f"{m}-scores.gz") as f:
        seqs = json.load(f)["rows"]
    for n in (5, 10, 20):
        tokens = sum(
            v[2]
            for x, seq in zip(items, seqs)
            if x["item_id"] in valid
            for v in seq[:n]
        )
        tables["sampling-usage"].append(
            dict(
                model=m,
                split="shared688",
                budget=n,
                attempts=n * len(valid),
                output_tokens=tokens,
            )
        )
shared = {
    i
    for i in valid
    if all(test[m][i]["signals"].get("self_report") is not None for m in models[1:])
}
for m in models:
    for cohort in ("shared", "self_valid"):
        if m == "jev" and cohort == "self_valid":
            continue
        names = ["native_probability", "entropy_confidence"]
        if m != "jev":
            names += ["self_report"]
            if cohort == "shared":
                names += [f"vote_share_{n}" for n in (5, 10, 20)]
        for d in domains:
            a = [
                r
                for i, r in test[m].items()
                if r["domain"] == d
                and (
                    i in shared
                    if cohort == "shared"
                    else r["signals"].get("self_report") is not None
                )
            ]
            y = [r["correct"] for r in a]
            assert len(set(y)) == 2
            tables["signals"].append(
                dict(
                    model=m,
                    cohort=cohort,
                    domain=d,
                    n=len(a),
                    **{k: auroc([r["signals"][k] for r in a], y) for k in names},
                )
            )
for table, keys in [
    ("checks", ["model"]),
    ("risk", ["model", "coverage"]),
    ("signals", ["model", "cohort"]),
]:
    groups = defaultdict(list)
    for row in tables[table]:
        groups[tuple(row[k] for k in keys)].append(row)
    for rows in groups.values():
        assert len(rows) == 5
        tables[table].append(
            {
                k: (
                    "macro"
                    if k == "domain"
                    else (
                        v
                        if k in keys
                        else (
                            sum(r[k] for r in rows)
                            if k == "n"
                            else np.mean([r[k] for r in rows])
                        )
                    )
                )
                for k, v in rows[0].items()
            }
        )
for table, rows in tables.items():
    with (out / (table + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)
