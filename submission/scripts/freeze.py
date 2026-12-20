from jevstudy.schema import read_jsonl, write_jsonl
from jevstudy.prepare import validate_items
from pathlib import Path
import random, hashlib
from collections import Counter

a = read_jsonl("data/frozen/all/items.jsonl")
test_ids = {r["item_id"] for r in a if r["condition_id"] == "reversed_order"}
groups = {}
for domain in sorted(set(r["domain"] for r in a)):
    d = [r for r in a if r["domain"] == domain]
    cal = sorted(
        [r for r in d if r["split"] == "calibration"],
        key=lambda r: (random.Random("4901:" + r["item_id"]).random(), r["item_id"]),
    )[:100]
    test = [
        r
        for r in d
        if r["split"] == "test"
        and r["condition_id"] == "canonical_order"
        and r["item_id"] in test_ids
    ]
    assert len(test) == 200 and len(cal) == 100
    groups[domain] = cal + test
    random.Random(4901).shuffle(groups[domain])
rows = [r for g in zip(*groups.values()) for r in g]
validate_items(rows)
assert len(set(r["item_id"] for r in rows)) == len(rows) == 1500
for model in ["q8", "q32", "jev"]:
    m = {
        r["item_id"]: r
        for r in read_jsonl("runs/" + model + "-full/predictions.jsonl")
        if r["condition_id"] == "canonical_order"
    }
    assert all(
        all(
            x[k] == m[x["item_id"]][k]
            for k in [
                "gold_key",
                "question",
                "options",
                "option_order",
                "split",
                "domain",
            ]
        )
        for x in rows
    )
p = Path("data/large/items.jsonl")
if p.exists():
    assert read_jsonl(p) == rows
else:
    write_jsonl(p, rows)
print(
    hashlib.sha256(p.read_bytes()).hexdigest(),
    Counter((r["split"], r["domain"]) for r in rows),
)
