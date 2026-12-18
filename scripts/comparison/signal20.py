"""Compare correctness signals on the joint 20-sample complete-case subset."""

import csv, json, gzip, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "src")
from jevstudy.schema import read_jsonl
from jevstudy.metrics import auroc, ece
from jevstudy.calibration import fit_scalar_logistic, apply_scalar_logistic

out = Path(sys.argv[1])
items = read_jsonl("data/large/items.jsonl")
domains = sorted(set(x["domain"] for x in items))
samples = {
    m: json.load(gzip.open(out / (m + "-scores.gz")))["rows"] for m in ("q8", "q32")
}
common = [
    i
    for i in range(len(items))
    if all(v[1] != None for m in samples for v in samples[m][i])
]
assert all(len(r) == 20 and all(r) for a in samples.values() for r in a)


def integrated_risk(s, y):
    _, inv, count = np.unique(-np.array(s), return_inverse=True, return_counts=True)
    fractional = np.bincount(inv.ravel(), weights=1 - np.array(y)) / count
    curve = np.cumsum(np.repeat(fractional, count)) / np.arange(1, len(s) + 1)
    return curve.mean(), curve[int(np.ceil(len(s) * 0.8)) - 1]


def measure(rows, signal, cal):
    labels = [r["correct"] for r in rows]
    scores = [r["signals"][signal] for r in rows]
    a, b = integrated_risk(scores, labels)
    values = dict(
        AUROC=auroc(scores, labels),
        tie_mean_AURC=a,
        tie_mean_error80=b,
        raw_ECE10=ece(scores, labels) if signal == "native_probability" else "",
    )
    if len(set(r["correct"] for r in cal)) == 2:
        params = fit_scalar_logistic(cal, signal)
        probs = [apply_scalar_logistic(x, params) for x in scores]
        values.update(
            logistic_ECE10=ece(probs, labels),
            logistic_binary_Brier=np.mean((np.array(probs) - labels) ** 2),
        )
    else:
        values.update(logistic_ECE10="", logistic_binary_Brier="")
    return values


res = []
for m in ("jev", "q8", "q32"):
    fixed = {
        r["item_id"]: r
        for r in read_jsonl("runs/" + m + "-full/predictions.jsonl")
        if r["condition_id"] == "canonical_order"
    }
    bydomain = {}
    for i in common:
        x = items[i]
        b = fixed[x["item_id"]]
        assert all(
            x[k] == b[k]
            for k in ["gold_key", "options", "option_order", "domain", "split"]
        )
        if m != "jev":
            for n in [5, 10, 20]:
                b["signals"][str(n)] = (
                    sum(s[1] == b["answer_key"] for s in samples[m][i][:n]) / n
                )
        bydomain.setdefault((x["domain"], x["split"]), []).append(b)
    for signal in (
        ["native_probability"]
        if m == "jev"
        else ["native_probability", "entropy_confidence", "5", "10", "20"]
    ):
        group = []
        for d in domains:
            train = bydomain[d, "calibration"]
            test = bydomain[d, "test"]
            v = measure(test, signal, train)
            group.append(
                dict(
                    model=m,
                    signal=signal,
                    domain=d,
                    calibration=len(train),
                    test=len(test),
                    **v,
                )
            )
        avg = {}
        for k in v:
            vals = [r[k] for r in group]
            avg[k] = (
                float(np.mean(vals))
                if all(z != "" and np.isfinite(z) for z in vals)
                else ""
            )
        res.extend(group)
        res.append(
            dict(
                model=m,
                signal=signal,
                domain="macro",
                calibration=sum(r["calibration"] for r in group),
                test=sum(r["test"] for r in group),
                **avg,
            )
        )
with (out / "signals.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=res[0])
    w.writeheader()
    w.writerows(res)
