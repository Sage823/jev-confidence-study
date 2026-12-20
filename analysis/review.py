"""Evaluate fixed-budget review, order reversals and temperature scaling."""

from pathlib import Path
import argparse
import csv
import sys
from collections import Counter
import numpy as np

project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project / "src"))
from jevstudy.schema import read_jsonl
from jevstudy.metrics import ece, auroc, nll, brier_multiclass
from jevstudy.calibration import apply_temperature, fit_temperature

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--runs-dir",
    type=Path,
    default=project / "runs",
    help="Parent of jev-full, q32-full and q8-full",
)
parser.add_argument(
    "--refit",
    action="store_true",
    help="Fit temperatures on the calibration split before scoring",
)
args = parser.parse_args()
for model in ("jev", "q32", "q8"):
    path = args.runs_dir / f"{model}-full" / "predictions.jsonl"
    if not path.is_file():
        parser.error(
            f"Missing {path}. See analysis/README.md for input requirements. To draw the published figures, run python analysis/plot.py."
        )
out = Path(__file__).resolve().parent
temps = {}
if not args.refit:
    with (out / "temperature.csv").open(newline="") as stream:
        temps = {(r["model"], r["domain"], r["fit"]): r for r in csv.DictReader(stream)}
rng = np.random.default_rng(4901)
models = ["jev", "q32", "q8"]
data = {}
order_checks = []
refit = args.refit
for m in models:
    rows = read_jsonl(args.runs_dir / f"{m}-full" / "predictions.jsonl")
    data[m] = [
        r
        for r in rows
        if r["split"] == "test" and r["condition_id"] == "canonical_order"
    ]
    assert len(data[m]) == 4500
    originals = {r["item_id"]: r for r in data[m]}
    rev = [
        r
        for r in rows
        if r["condition_id"] == "reversed_order" and r["split"] == "test"
    ]
    assert len(rev) == 1000
    for name in ["all"] + sorted({r["domain"] for r in rev}):
        group = [r for r in rev if name == "all" or name == r["domain"]]
        flips = Counter(
            (int(originals[r["item_id"]]["correct"]), int(r["correct"]))
            for r in group
            if r["answer_key"] != originals[r["item_id"]]["answer_key"]
        )
        order_checks.append(
            dict(
                model=m,
                domain=name,
                n=len(group),
                lost=flips[1, 0],
                fixed=flips[0, 1],
                wrong_to_wrong=flips[0, 0],
                changes=sum(flips.values()),
            )
        )
    if refit:
        cal = [
            r
            for r in rows
            if r["split"] == "calibration" and r["condition_id"] == "canonical_order"
        ]
        assert len(cal) == 1400
        for d in sorted({r["domain"] for r in cal}):
            for fit in ("in_domain", "cross_domain"):
                info = dict(model=m, domain=d, fit=fit)
                temps[m, d, fit] = info
                sel = [r for r in cal if (r["domain"] == d) == (fit == "in_domain")]
                t = fit_temperature(sel)
                test = [r for r in data[m] if r["domain"] == d]
                pred = [apply_temperature(r["option_probabilities"], t) for r in test]
                gold = [r["gold_key"] for r in test]
                info.update(
                    T=t, brier=brier_multiclass(pred, gold), nll=nll(pred, gold)
                )
    assert [(r["domain"], r["item_id"], r["gold_key"]) for r in data[m]] == [
        (r["domain"], r["item_id"], r["gold_key"]) for r in data["jev"]
    ]
domains = sorted({r["domain"] for r in data["jev"]})


def boot(y, s, w):
    # Pairwise AUROC with ties, and ECE as a sum of absolute residual sums.
    ix = np.argsort(s, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(s[ix]) != 0])
    pos = np.add.reduceat(w[:, ix] * y[ix], starts, axis=1)
    neg = np.add.reduceat(w[:, ix] * (1 - y[ix]), starts, axis=1)
    denom = pos.sum(1) * neg.sum(1)
    auc = np.divide(
        (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1),
        denom,
        out=np.full(len(w), np.nan),
        where=denom > 0,
    )
    bins = np.minimum((10 * s).astype(int), 9)
    ec = sum(
        abs((w[:, bins == b] * (s - y)[bins == b]).sum(1)) for b in range(10)
    ) / len(y)
    # Reverse stable descending order, matching the retained top-80% convention.
    idx = np.argsort(-s, kind="stable")[::-1]
    a = w[:, idx]
    picked = np.clip(len(y) // 5 - a.cumsum(1) + a, 0, a)
    return np.array([ec, auc, (picked * (1 - y[idx])).sum(1), (w * (1 - y)).sum(1)])


draws = {}
detail = []
shared = []
for d in domains:
    rows = {m: [x for x in data[m] if x["domain"] == d] for m in models}
    n = len(rows["jev"])
    w = np.vstack([np.ones(n, dtype=int), rng.multinomial(n, [1 / n] * n, size=5000)])
    common = np.array(
        [int(all(not rows[m][i]["correct"] for m in models)) for i in range(n)]
    )
    hits = [w @ common]
    for m in models:
        r = rows[m]
        ranked = np.argsort(
            [-float(x["signals"]["native_probability"]) for x in r], kind="stable"
        )[::-1]

        # Keep each system's quota on the entire domain before restricting to common errors.
        def count_common(v):
            total = v[:, ranked]
            take = np.clip(n // 5 - total.cumsum(1) + total, 0, total)
            return take @ common[ranked]

        hits.append(np.concatenate([count_common(v) for v in np.array_split(w, 25)]))
        y = np.array([int(x["correct"]) for x in r])
        raw = np.array([x["signals"]["native_probability"] for x in r])
        for fit in ["raw", "in_domain", "cross_domain"]:
            if fit == "raw":
                s = raw
            else:
                t = temps[m, d, fit]
                p = [
                    apply_temperature(x["option_probabilities"], float(t["T"]))
                    for x in r
                ]
                assert abs(nll(p, [x["gold_key"] for x in r]) - float(t["nll"])) < 1e-7
                s = np.array([v[x["answer_key"]] for x, v in zip(r, p)])
            order = np.argsort(-s, kind="stable")
            low = order[-(n // 5) :]
            keep = order[: -(n // 5)]
            raw_low = np.argsort(-raw, kind="stable")[-(n // 5) :]
            errors = 1 - y
            vals = dict(
                model=m,
                domain=d,
                fit=fit,
                n=n,
                acc=y.mean(),
                confidence=s.mean(),
                ece=ece(s.tolist(), y.tolist()),
                auc=auroc(s.tolist(), y.tolist()),
                risk=errors[keep].mean(),
                errors=errors.sum(),
                caught=errors[low].sum(),
                retained_from_raw=len(set(raw_low) & set(low)),
                high_n=(s >= 0.95).sum(),
                high_errors=errors[s >= 0.95].sum(),
            )
            for i, group in enumerate(np.split(order[::-1], 5)):
                vals[f"quintile_{i+1}"] = errors[group].mean()
            detail.append(vals)
            if fit == "cross_domain":
                continue
            b = np.concatenate(
                [boot(y, s, w[i : i + 250]) for i in range(0, len(w), 250)], axis=1
            )
            assert (
                np.isclose(b[0, 0], vals["ece"])
                and np.isclose(b[1, 0], vals["auc"])
                and b[2, 0] == vals["caught"]
            )
            draws.setdefault((m, fit), []).append(b)

    shared.append(np.array(hits))


def write(name, rows):
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


den, *counts = np.sum(shared, axis=0)
pairs = []
for i, m in enumerate(models):
    delta = (counts[0] - counts[i]) / den
    lo, hi = np.quantile(delta[1:], [0.025, 0.975])
    pairs.append(
        dict(
            model=m,
            shared_errors=den[0],
            caught=counts[i][0],
            recall=counts[i][0] / den[0],
            jev_minus_model=delta[0],
            lo=lo,
            hi=hi,
        )
    )
write("shared.csv", pairs)
write("order.csv", order_checks)
if refit:
    write("temperature.csv", list(temps.values()))

for m in models:
    for fit in ["raw", "in_domain", "cross_domain"]:
        a = [
            r
            for r in detail
            if r["model"] == m and r["fit"] == fit and r["domain"] != "macro"
        ]
        row = dict(model=m, domain="macro", fit=fit)
        for key in list(a[0])[3:]:
            fn = (
                sum
                if key
                in [
                    "n",
                    "errors",
                    "caught",
                    "retained_from_raw",
                    "high_n",
                    "high_errors",
                ]
                else np.mean
            )
            row[key] = fn([r[key] for r in a])
        detail.append(row)
write("review.csv", detail)


def measurements(key):
    a = np.sum(draws[key], axis=0)
    return np.array([a[0] / 5, a[1] / 5, a[2] / a[3]])


intervals = []
for m in models:
    for left, right in [
        ((m, "in_domain"), (m, "raw")),
        (("jev", "raw"), (m, "raw")),
        (("jev", "raw"), (m, "in_domain")),
    ]:
        if left == right:
            continue
        for k, x in zip(
            ["ece", "auc", "recall"], measurements(left) - measurements(right)
        ):
            lo, hi = np.nanquantile(x[1:], [0.025, 0.975])
            intervals.append(
                dict(
                    first="-".join(left),
                    second="-".join(right),
                    metric=k,
                    delta=x[0],
                    lo=lo,
                    hi=hi,
                )
            )
write("differences.csv", intervals)
