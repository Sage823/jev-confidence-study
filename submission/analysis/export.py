"""Produce paper aggregates from local runs after review.py --refit.

No text, IDs, per-question answers or individual probabilities are exported.
"""
import argparse
import csv
import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jevstudy.calibration import apply_temperature, threshold_for_coverage
from jevstudy.metrics import auroc
from jevstudy.schema import read_jsonl, validate_records

MODELS = ("jev", "q32", "q8")
EDGES = (0.25, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00)


def save(dest, name, rows):
    with (dest / (name + ".csv")).open("w", newline="", encoding="utf8") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def pair_counts(scores, correct):
    """Count twice the concordant pairs, giving ties half weight."""
    wins = negatives = 0
    pos = Counter(s for s, y in zip(scores, correct) if y)
    neg = Counter(s for s, y in zip(scores, correct) if not y)
    for s in sorted(pos.keys() | neg.keys()):
        wins += pos[s] * (2 * negatives + neg[s])
        negatives += neg[s]
    return wins, 2 * negatives * sum(correct)


def statistics_for(rows, model, domain, fit, temp):
    probs = [x["option_probabilities"] for x in rows]
    if fit != "raw":
        probs = [apply_temperature(p, temp) for p in probs]
    scores = [p[x["answer_key"]] for p, x in zip(probs, rows)]
    correct = [int(x["correct"]) for x in rows]
    gold = [x["gold_key"] for x in rows]
    residuals = [0.0] * 10
    for s, y in zip(scores, correct):
        residuals[min(int(10 * s), 9)] += s - y
    nll = -math.fsum(math.log(max(p[g], 1e-15)) for p, g in zip(probs, gold))
    brier = math.fsum((v - int(k == g))**2 for p, g in zip(probs, gold) for k, v in p.items())
    win, total = pair_counts(scores, correct)
    return dict(model=model, domain=domain, fit=fit, n=len(rows), correct=sum(correct),
                sum_conf=math.fsum(scores), sum_nll=nll, sum_brier=brier,
                wins_x2=win, pairs_x2=total, **{f"residual_{i}": v for i, v in enumerate(residuals)})


def fixed(base, dest):
    with (ROOT / "analysis/temperature.csv").open() as f:
        temps = {(r["model"], r["domain"], r["fit"]): float(r["T"]) for r in csv.DictReader(f)}
    stats, bands, usage, thresholds = [], [], [], []
    by_id = {}
    for model in MODELS:
        records = read_jsonl(base / f"runs/{model}-full/predictions.jsonl")
        validate_records(records)
        assert len(records) == 6900
        test = [x for x in records if x["split"] == "test" and x["condition_id"] == "canonical_order"]
        by_id[model] = {x["item_id"]: x for x in test}
        assert len(by_id[model]) == len(test) == 4500
        for domain in sorted({r["domain"] for r in test}):
            subset = [r for r in test if r["domain"] == domain]
            cal = [x["signals"]["native_probability"] for x in records
                   if x["domain"] == domain and x["split"] == "calibration"]
            threshold = threshold_for_coverage(cal)
            keep = [r for r in subset if r["signals"]["native_probability"] >= threshold]
            thresholds.append(dict(model=model, domain=domain, target_calibration_coverage=0.8,
                                   test_coverage=len(keep)/len(subset),
                                   test_error=fmean(1-r["correct"] for r in keep), threshold=threshold))
            for fit in ("raw", "in_domain", "cross_domain"):
                t = 1 if fit == "raw" else temps[model, domain, fit]
                stats.append(statistics_for(subset, model, domain, fit, t))
        for lo, hi in zip(EDGES, EDGES[1:]):
            group = [(r["signals"]["native_probability"], r["correct"]) for r in test]
            group = [(s, y) for s, y in group if lo <= s < hi or s == hi == 1]
            bands.append(dict(model=model, lower=lo, upper=hi, n=len(group),
                              wrong=sum(1-y for _, y in group), sum_score=math.fsum(s for s, _ in group)))
        usage.append(dict(model=model, n=len(records), input_tokens=sum(r["input_tokens"] for r in records),
                          output_tokens=sum(r["output_tokens"] for r in records),
                          median_ms=median(r["latency_ms"] for r in records)))
    for name, rows in [("fixed_stats", stats), ("bands", bands), ("fixed_usage", usage), ("thresholds", thresholds)]:
        save(dest, name, rows)
    return by_id


def signals(base, dest, by_id, snapshots):
    items = read_jsonl(base / "data/large/items.jsonl")
    draws = {}
    for m in ("q32", "q8"):
        with gzip.open(snapshots / f"{m}-scores.gz", "rt") as f:
            draws[m] = json.load(f)["rows"]
        assert len(items) == len(draws[m]) == 1500
        assert all(len(row) == 20 and all(row) for row in draws[m])
    complete = []
    for i, item in enumerate(items):
        key = item["item_id"]
        if item["split"] == "test" and all(
            "self_report" in by_id[m][key]["signals"] and all(t[1] for t in draws[m][i])
            for m in draws
        ):
            complete.append(i)
    out = []
    for model in MODELS:
        for d in sorted({x["domain"] for x in items}):
            ids = [i for i in complete if items[i]["domain"] == d]
            records = [by_id[model][items[i]["item_id"]] for i in ids]
            y = [r["correct"] for r in records]
            values = {k: [r["signals"][k] for r in records] for k in ("native_probability", "entropy_confidence")}
            if model != "jev":
                values["self_report"] = [r["signals"]["self_report"] for r in records]
                for n in (5, 10, 20):
                    values[f"vote_share_{n}"] = [
                        sum(t[1] == r["answer_key"] for t in draws[model][i][:n]) / n
                        for i, r in zip(ids, records)]
            result = dict.fromkeys(["self_report", "vote_share_5", "vote_share_10", "vote_share_20"], "")
            result.update({k: auroc(v, y) for k, v in values.items()})
            out.append(dict(model=model, cohort="shared", domain=d, n=len(ids), **result))
    save(dest, "signals", out)
    print("All signals available on", len(complete), "test questions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=ROOT)
    parser.add_argument("--snapshots", type=Path, help="Include Table 4 using normalized sampling snapshots")
    args = parser.parse_args()
    destination = ROOT / "aggregates"
    destination.mkdir(exist_ok=True)
    fixed_answers = fixed(args.base, destination)
    if args.snapshots:
        signals(args.base, destination, fixed_answers, args.snapshots)
