from pathlib import Path
import sys, json, csv, gzip
import numpy as np

sys.path.insert(0, "src")
from jevstudy.schema import read_jsonl
from jevstudy.adapters.qwen_local import majority_vote

p = Path(sys.argv[1])
items = read_jsonl("data/large/items.jsonl")
a = {m: json.load(gzip.open(p / (m + "-scores.gz")))["rows"] for m in ["q8", "q32"]}
jev = {
    x["item_id"]: x["correct"]
    for x in read_jsonl("runs/jev-full/predictions.jsonl")
    if x["condition_id"] == "canonical_order"
}
rows = []
for mode in (0, 1):
    rng = np.random.default_rng(4901)
    indices = [
        i
        for i, x in enumerate(items)
        if x["split"] == "test"
        and all(v[mode] != None for m in a for v in a[m][i][:20])
    ]
    vals = []
    for d in sorted(set(r["domain"] for r in items)):
        ix = [i for i in indices if items[i]["domain"] == d]
        n = len(ix)
        w = np.vstack([np.ones(n), rng.multinomial(n, [1 / n] * n, size=5000)])
        scores = []
        for i in ix:
            x = items[i]
            v = [jev[x["item_id"]]]
            for m in a:
                for k in (5, 10, 20):
                    v.append(
                        int(
                            majority_vote(
                                [z[mode] for z in a[m][i][:k]], x["option_order"]
                            )
                            == x["gold_key"]
                        )
                    )
            scores.append(v)
        vals.append(w @ np.array(scores) / n)
    arr = np.mean(vals, axis=0)
    for j, name in enumerate(
        ["q8_5", "q8_10", "q8_20", "q32_5", "q32_10", "q32_20"], 1
    ):
        diff = arr[:, 0] - arr[:, j]
        lo, hi = np.quantile(diff[1:], [0.025, 0.975])
        rows.append(
            dict(
                parser=["strict", "normalized"][mode],
                n=len(indices),
                comparison=name,
                jev_accuracy=arr[0, 0],
                vote_accuracy=arr[0, j],
                jev_minus_vote=diff[0],
                lower=lo,
                upper=hi,
            )
        )
with (p / "jev-vs-vote.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
