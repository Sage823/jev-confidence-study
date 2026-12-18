"""Run from checkout: python scripts/comparison/matched_large.py experiments/large/final"""

import numpy as np, sys, json, csv, gzip, hashlib
from pathlib import Path

sys.path.insert(0, "src")
from jevstudy.schema import read_jsonl
from jevstudy.adapters.qwen_local import majority_vote
from jevstudy.metrics import auroc

out = Path(sys.argv[1])
source = Path("data/large/items.jsonl")
items = read_jsonl(source)
domains = sorted({x["domain"] for x in items})
test = [i for i, x in enumerate(items) if x["split"] == "test"]
assert len(test) == 1000 and len(items) == 1500
samples = {}
fixed = {}
ready = {}
summary = []
coverage = []
intervals = []


def save(name, rows):
    p = out / name
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


for m in ["q8", "q32"]:
    d = json.load(gzip.open(out / (m + "-scores.gz")))
    assert (
        d["config"]["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    samples[m] = a = d["rows"]
    fixed[m] = {
        x["item_id"]: x
        for x in read_jsonl("runs/" + m + "-full/predictions.jsonl")
        if x["condition_id"] == "canonical_order"
    }
    ready[m] = [n for n in [5, 10, 20] if all(all(r[:n]) for r in a)]
    print(m, ready[m], sum(bool(x) for r in a for x in r))


def base(m, i):
    return fixed[m][items[i]["item_id"]]


def valid(m, i, n):
    return all(r[mode] != None for r in samples[m][i][:n])


def metrics(m, ix, n):
    y = []
    s = []
    p = []
    v = []
    for i in ix:
        b = base(m, i)
        keys = [r[mode] for r in samples[m][i][:n]]
        y.append(b["correct"])
        s.append(keys.count(b["answer_key"]) / n)
        p.append(b["signals"]["native_probability"])
        v.append(
            int(majority_vote(keys, items[i]["option_order"]) == items[i]["gold_key"])
        )
    return dict(
        fixed=np.mean(y), vote=np.mean(v), native=auroc(p, y), consistency=auroc(s, y)
    )


def make(group, models, cap):
    ids = [i for i in test if all(valid(m, i, cap) for m in models)]
    for m in models:
        for n in ready[m]:
            if n > cap or (group == "available" and n != cap):
                continue
            row = dict(
                parser=label, comparison=group, model=m, budget=n, matched_through=cap
            )
            means = []
            for domain in domains:
                ix = [i for i in ids if items[i]["domain"] == domain]
                if not ix:
                    continue
                values = metrics(m, ix, n)
                summary.append(dict(**row, domain=domain, n=len(ix), **values))
                means.append(list(values.values()))
            if len(means) == 5:
                avg = dict(zip(values, np.mean(means, axis=0)))
                summary.append(dict(**row, domain="macro", n=len(ids), **avg))
                if mode == 1:
                    print(group, m, n, len(ids), *[round(x, 4) for x in avg.values()])


for mode, label in enumerate(["strict", "normalized"]):
    for m in ready:
        for n in ready[m]:
            good = [i for i in test if valid(m, i, n)]
            bad = [i for i in test if not valid(m, i, n)]
            calc = lambda ix: (
                np.mean([base(m, i)["correct"] for i in ix]) if ix else None
            )
            traces = [v for i in test for v in samples[m][i][:n]]
            # Bound the vote without attributing an answer to any missing generation.
            wins = []
            possible = []
            for i in test:
                x = items[i]
                order = x["option_order"]
                letters = [v[mode] for v in samples[m][i][:n]]
                outcomes = {
                    majority_vote([v or k for v in letters], order) for k in order
                }
                wins.append(int(outcomes == {x["gold_key"]}))
                possible.append(int(x["gold_key"] in outcomes))
            coverage.append(
                dict(
                    parser=label,
                    model=m,
                    budget=n,
                    complete=len(good),
                    incomplete=len(bad),
                    fixed_all=calc(test),
                    vote_lower=np.mean(wins),
                    vote_upper=np.mean(possible),
                    complete_accuracy=calc(good),
                    incomplete_accuracy=calc(bad),
                    parsed=sum(v[mode] != None for v in traces),
                    attempts=len(traces),
                    truncated=sum(v[3] for v in traces),
                    tokens=sum(v[2] for v in traces),
                )
            )
            make("available", [m], n)
            if n > 5:
                make("within", [m], n)
    for n in sorted(set(ready["q8"]) & set(ready["q32"])):
        make("both", ["q8", "q32"], n)
save("matched.csv", summary)
save("coverage.csv", coverage)
