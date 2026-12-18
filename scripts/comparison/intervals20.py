"""Paired domain-stratified bootstrap for fully received budgets only."""

from pathlib import Path
import numpy as np
import gzip, json, sys, csv

sys.path.insert(0, "src")
from jevstudy.schema import read_jsonl
from jevstudy.adapters.qwen_local import majority_vote

p = Path(sys.argv[1])
items = read_jsonl("data/large/items.jsonl")
domains = sorted({x["domain"] for x in items})
test = [i for i, x in enumerate(items) if x["split"] == "test"]
fixed = {}
sam = {}
budgets = {}
output = []
for m in ["q8", "q32"]:
    fixed[m] = {
        r["item_id"]: r
        for r in read_jsonl(f"runs/{m}-full/predictions.jsonl")
        if r["condition_id"] == "canonical_order"
    }
    sam[m] = json.load(gzip.open(p / (m + "-scores.gz")))["rows"]
    budgets[m] = [n for n in [5, 10, 20] if all(all(x[:n]) for x in sam[m])]


def auc(weights, score, y):
    order = np.argsort(score, kind="stable")
    boundaries = np.flatnonzero(np.r_[True, np.diff(score[order]) != 0])
    pos = np.add.reduceat((weights * y)[:, order], boundaries, axis=1)
    neg = np.add.reduceat((weights * (1 - y))[:, order], boundaries, axis=1)
    den = neg.sum(1) * pos.sum(1)
    return np.divide(
        (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1),
        den,
        out=np.full(len(den), np.nan),
        where=den > 0,
    )


def evaluate(models, cap, mode):
    ids = [
        i
        for i in test
        if all(all(a[mode] != None for a in sam[m][i][:cap]) for m in models)
    ]
    rng = np.random.default_rng(4901)
    stats = {}
    for d in domains:
        ix = [i for i in ids if items[i]["domain"] == d]
        n = len(ix)
        if not n:
            return
        w = np.vstack((np.ones((1, n)), rng.multinomial(n, [1 / n] * n, size=5000)))
        for m in models:
            rows = [fixed[m][items[i]["item_id"]] for i in ix]
            y = np.array([r["correct"] for r in rows])
            native = auc(
                w, np.array([r["signals"]["native_probability"] for r in rows]), y
            )
            first = None
            for b in [v for v in budgets[m] if v <= cap]:
                votes = []
                scores = []
                for i, r in zip(ix, rows):
                    keys = [s[mode] for s in sam[m][i][:b]]
                    votes.append(
                        int(
                            majority_vote(keys, items[i]["option_order"])
                            == r["gold_key"]
                        )
                    )
                    scores.append(keys.count(r["answer_key"]))
                cons = auc(w, np.array(scores), y)
                gain = w @ (np.array(votes) - y) / n
                if first is None:
                    first = (gain, cons)
                diffs = {
                    "vote_minus_fixed": gain,
                    "consistency_minus_native_AUROC": cons - native,
                }
                if b != 5:
                    diffs.update(
                        vote_minus_vote5=gain - first[0],
                        consistency_minus_consistency5_AUROC=cons - first[1],
                    )
                if b == 10:
                    middle = (gain, cons)
                if b == 20:
                    diffs.update(
                        vote_minus_vote10=gain - middle[0],
                        consistency_minus_consistency10_AUROC=cons - middle[1],
                    )
                for metric, v in diffs.items():
                    stats.setdefault((m, b, metric), []).append(v)
    for (m, b, metric), values in stats.items():
        delta = np.mean(values, axis=0)
        if not np.isfinite(delta[0]):
            continue
        low, high = np.nanquantile(delta[1:], [0.025, 0.975])
        output.append(
            dict(
                parser=["strict", "normalized"][mode],
                match="+".join(models),
                through=cap,
                n=len(ids),
                model=m,
                budget=b,
                metric=metric,
                estimate=delta[0],
                lower=low,
                upper=high,
                valid_draws=int(np.isfinite(delta[1:]).sum()),
            )
        )


for mode in [0, 1]:
    for m in budgets:
        for cap in budgets[m]:
            evaluate([m], cap, mode)
    for cap in sorted(set(budgets["q8"]) & set(budgets["q32"])):
        evaluate(["q8", "q32"], cap, mode)
with (p / "intervals.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=output[0])
    w.writeheader()
    w.writerows(output)
