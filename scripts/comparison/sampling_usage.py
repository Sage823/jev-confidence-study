"""Write anonymous vLLM request totals to stdout from the raw run directory."""

import csv
import json
import statistics
import sys
from pathlib import Path

items = [
    json.loads(line)
    for line in Path("data/large/items.jsonl").read_text(encoding="utf8").splitlines()
]
assert len(items) == 1500
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    [
        "model",
        "split",
        "budget",
        "attempts",
        "input_tokens",
        "output_tokens",
        "median_queue_inclusive_s",
    ]
)
for m in ["q32", "q8"]:
    rows = []
    for i, x in enumerate(items):
        for j in range(20):
            r = json.loads(
                Path(f"runs/large/{m}/{i:04d}-{j:02d}.json").read_text(encoding="utf8")
            )
            assert r["item_id"] == x["item_id"] and j == r["index"]
            rows.append(
                (j, x["split"], r["input_tokens"], r["tokens"], r["queue_inclusive_s"])
            )
    for n in (5, 10, 20):
        for label in ("test", "all"):
            a = [v for v in rows if v[0] < n and (label == "all" or v[1] == label)]
            writer.writerow(
                [
                    m,
                    label,
                    n,
                    len(a),
                    sum(v[2] for v in a),
                    sum(v[3] for v in a),
                    statistics.median(v[4] for v in a),
                ]
            )
