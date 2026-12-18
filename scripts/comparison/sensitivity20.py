import sys, json, csv, gzip
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np

sys.path.insert(0, "src")
from jevstudy.schema import read_jsonl
from jevstudy.metrics import auroc

p = Path(sys.argv[1])
items = read_jsonl("data/large/items.jsonl")
test = [i for i, r in enumerate(items) if r["split"] == "test"]
assert len(test) == 1000
domains = sorted({items[i]["domain"] for i in test})
A = {m: json.load(gzip.open(p / (m + "-scores.gz")))["rows"] for m in ("q8", "q32")}
B = {
    m: {
        x["item_id"]: x
        for x in read_jsonl("runs/" + m + "-full/predictions.jsonl")
        if x["condition_id"] == "canonical_order"
    }
    for m in ("q8", "q32", "jev")
}


def save(name, rows):
    with (p / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


@lru_cache(None)
def fills(n, k):
    if k == 1:
        return [(n,)]
    return [(a,) + b for a in range(n + 1) for b in fills(n - a, k - 1)]


def opts(keys, v):
    c = Counter(v)
    return [
        tuple(c[key] + a for key, a in zip(keys, alloc))
        for alloc in fills(c[None], len(keys))
    ]


def wins(v, gold):
    return int(v.index(max(v)) == gold)


def tie(v):
    return int(v.count(max(v)) > 1)


def avg(v, gold):
    return int(v[gold] == max(v)) / v.count(max(v))


def differences(x, letters):
    keys = x["option_order"]
    g = keys.index(x["gold_key"])
    a = opts(keys, letters[:5])
    b = opts(keys, letters[5:])
    delta = set()
    for u in a:
        for v in b:
            delta.add(wins(tuple(i + j for i, j in zip(u, v)), g) - wins(u, g))
    return min(delta), max(delta)


def macro(ix, score):
    return np.mean(
        [np.mean([score[i] for i in ix if items[i]["domain"] == d]) for d in domains]
    )


results = []
detail = []
for mode, parser in enumerate(["strict", "normalized"]):
    valid = {
        m: {i for i in test if all(v and v[mode] for v in A[m][i][:20])} for m in A
    }
    common = sorted(valid["q8"] & valid["q32"])
    for m in A:
        label = {i: [s[mode] for s in A[m][i][:20]] for i in test}
        lo, hi = zip(*(differences(items[i], label[i]) for i in test))
        row = dict(
            parser=parser,
            model=m,
            all_n=len(test),
            delta_lower=np.mean(lo),
            delta_upper=np.mean(hi),
            common_n=len(common),
        )
        for n in (5, 10, 20):
            order = {i: items[i]["option_order"] for i in common}
            g = {i: order[i].index(items[i]["gold_key"]) for i in common}
            v = {i: opts(order[i], label[i][:n])[0] for i in common}
            row[f"ties_{n}"] = sum(tie(v[i]) for i in common)
            row[f"ordered_{n}"] = macro(common, {i: wins(v[i], g[i]) for i in common})
            row[f"random_expected_{n}"] = macro(
                common, {i: avg(v[i], g[i]) for i in common}
            )
        results.append(row)
        print(row)
    for m in B:
        for d in domains:
            ix = [i for i in common if items[i]["domain"] == d]
            r = [B[m][items[i]["item_id"]] for i in ix]
            y = [v["correct"] for v in r]
            scores = [v["signals"]["native_probability"] for v in r]
            detail.append(
                dict(
                    parser=parser,
                    domain=d,
                    model=m,
                    n=len(ix),
                    correct=sum(y),
                    errors=len(y) - sum(y),
                    accuracy=np.mean(y),
                    native_AUROC=auroc(scores, y) if len(set(y)) > 1 else "",
                )
            )
        if mode == 1:
            print(
                m,
                [v["n"] for v in detail[-5:]],
                [v["errors"] for v in detail[-5:]],
                np.mean([v["accuracy"] for v in detail[-5:]]),
            )
save("sensitivity.csv", results)
save("shared-baselines.csv", detail)
