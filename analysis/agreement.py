"""Compare confidence on identical answers, using the frozen project runs."""

from pathlib import Path
import argparse
import csv
import sys
import numpy as np

project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project / "src"))
from jevstudy.schema import read_jsonl
from jevstudy.metrics import ece, auroc

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--runs-dir",
    type=Path,
    default=project / "runs",
    help="Parent of jev-full, q32-full and q8-full",
)
args = parser.parse_args()
for model in ("jev", "q32", "q8"):
    path = args.runs_dir / f"{model}-full" / "predictions.jsonl"
    if not path.is_file():
        parser.error(
            f"Missing {path}. See analysis/README.md for input requirements. To draw the published figures, run python analysis/plot.py."
        )
out = Path(__file__).resolve().parent
models = ["jev", "q32", "q8"]


def read(m):
    rows = read_jsonl(args.runs_dir / f"{m}-full" / "predictions.jsonl")
    return [
        r
        for r in rows
        if r["split"] == "test" and r["condition_id"] == "canonical_order"
    ]


runs = [read(m) for m in models]
assert all(len(run) == 4500 for run in runs)
groups = {}
for triplet in zip(*runs):
    assert len({(r["item_id"], r["domain"], r["gold_key"]) for r in triplet}) == 1
    if len({r["answer_key"] for r in triplet}) == 1:
        r = triplet[0]
        groups.setdefault(r["domain"], []).append(
            [int(r["correct"])]
            + [float(x["signals"]["native_probability"]) for x in triplet]
        )
assert len(groups) == 5
rng = np.random.default_rng(4901)
metrics = ["accuracy", "confidence", "ece", "auc", "binary_brier"]
rows, stats = [], []
for domain in sorted(groups):
    matrix = np.array(groups[domain])
    y = matrix[:, 0]
    n = len(y)
    w = np.vstack([np.ones(n, dtype=int), rng.multinomial(n, [1 / n] * n, size=5000)])
    results = []
    for j, m in enumerate(models):
        s = matrix[:, j + 1]
        bins = np.minimum((s * 10).astype(int), 9)
        ec = sum(np.abs(w[:, bins == b] @ (s - y)[bins == b]) for b in range(10)) / n
        idx = np.argsort(s, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(s[idx]) != 0])

        def auc_sample(v):
            pos = np.add.reduceat(v[:, idx] * y[idx], starts, axis=1)
            neg = np.add.reduceat(v[:, idx] * (1 - y[idx]), starts, axis=1)
            den = pos.sum(1) * neg.sum(1)
            return np.divide(
                (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1),
                den,
                out=np.full(len(v), np.nan),
                where=den > 0,
            )

        auc = np.concatenate([auc_sample(v) for v in np.array_split(w, 25)])
        assert np.isclose(ec[0], ece(s.tolist(), y.tolist()))
        assert np.isclose(auc[0], auroc(s.tolist(), y.tolist()))
        vals = np.array([w @ y / n, w @ s / n, ec, auc, w @ (s - y) ** 2 / n])
        rows.append(
            dict(
                domain=domain,
                model=m,
                n=n,
                wrong=int(n - y.sum()),
                **dict(zip(metrics, vals[:, 0])),
            )
        )
        results.append(vals)
    stats.append(results)
avg = np.mean(stats, axis=0)
intervals = []
for j, m in enumerate(models):
    rows.append(
        dict(
            domain="macro",
            model=m,
            n=sum(map(len, groups.values())),
            wrong=sum(
                r["wrong"] for r in rows if r["model"] == m and r["domain"] != "macro"
            ),
            **dict(zip(metrics, avg[j, :, 0])),
        )
    )
    if j:
        for k, key in enumerate(metrics[2:], 2):
            delta = avg[0, k] - avg[j, k]
            draws = delta[1:][np.isfinite(delta[1:])]
            lo, hi = np.quantile(draws, [0.025, 0.975])
            intervals.append(
                dict(
                    first="jev",
                    second=m,
                    metric=key,
                    delta=delta[0],
                    lo=lo,
                    hi=hi,
                    valid=len(draws),
                )
            )
for fname, table in [("agreement.csv", rows), ("agreement_intervals.csv", intervals)]:
    with (out / fname).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
