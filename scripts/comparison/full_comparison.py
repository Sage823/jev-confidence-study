"""Run from checkout: python scripts/comparison/full_comparison.py OUTPUT_DIR."""

import sys, json, csv
from pathlib import Path
import numpy as np

sys.path.insert(0, "src")
from jevstudy.schema import read_jsonl, validate_records
from jevstudy.metrics import auroc, aurc

dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)
src = Path("data/frozen/all/items.jsonl")
core = read_jsonl(src)
report = json.load(open("experiments/three-full/report.json"))
assert len(core) == 6900 and report["alignment"] == "complete"
rng = np.random.default_rng(4901)
models = ["jev-full", "q32-full", "q8-full"]
domains = sorted(set(x["domain"] for x in core))
rows = []
draws = {}
common = {}
acc = {}


def write(name, a):
    with (dest / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=a[0])
        w.writeheader()
        w.writerows(a)


def stats(y, s, counts):
    # Bootstrap samples share question indices. Equal scores get half credit.
    rank = np.argsort(s, kind="stable")
    s = s[rank]
    y = y[rank]
    starts = np.flatnonzero(np.r_[True, np.diff(s) != 0])
    weights = counts[:, rank]
    pos = np.add.reduceat(weights * y, starts, axis=1)
    neg = np.add.reduceat(weights * (1 - y), starts, axis=1)
    denom = pos.sum(1) * neg.sum(1)
    auc = np.divide(
        (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1),
        denom,
        out=np.full(len(denom), np.nan),
        where=denom > 0,
    )
    return auc


for folder in models:
    a = read_jsonl("runs/" + folder + "/predictions.jsonl")
    validate_records(a)
    assert len(a) == 6900
    for x, r in zip(core, a):
        assert all(
            x[k] == r[k]
            for k in (
                "item_id",
                "condition_id",
                "domain",
                "split",
                "question",
                "options",
                "gold_key",
                "option_order",
            )
        )
        assert r["correct"] == (r["answer_key"] == r["gold_key"])
    common[folder] = a
for domain in domains:
    indices = [
        i
        for i, x in enumerate(core)
        if x["domain"] == domain
        and x["split"] == "test"
        and x["condition_id"] == "canonical_order"
    ]
    size = len(indices)
    assert size == (500 if domain == "strategyqa" else 1000)
    counts = rng.multinomial(size, [1 / size] * size, size=5000)
    for folder in models:
        a = [common[folder][i] for i in indices]
        name = a[0]["model_id"]
        y = np.array([r["correct"] for r in a])
        s = np.array([r["signals"]["native_probability"] for r in a])
        b = np.array(
            [
                sum(
                    (v - (k == r["gold_key"])) ** 2
                    for k, v in r["option_probabilities"].items()
                )
                for r in a
            ]
        )
        n = np.array(
            [-np.log(max(1e-15, r["option_probabilities"][r["gold_key"]])) for r in a]
        )
        bins = np.minimum((s * 10).astype(int), 9)
        ece = np.abs(counts @ ((s - y)[:, None] * np.eye(10)[bins])).sum(1) / size
        draws.setdefault(folder, []).append(
            np.column_stack(
                (
                    counts @ y / size,
                    counts @ b / size,
                    counts @ n / size,
                    ece,
                    np.concatenate([stats(y, s, w) for w in np.split(counts, 20)]),
                )
            )
        )
        acc.setdefault(folder, []).extend(y)
        g = next(
            x
            for x in report["groups"]
            if x["domain"] == domain
            and x["condition_id"] == "canonical_order"
            and x["model_id"] == name
        )
        f = g["signals"]["native_probability"]
        assert np.allclose(
            [y.mean(), b.mean(), n.mean(), auroc(list(s), list(y))],
            [
                g["accuracy"],
                g["multiclass_brier"],
                g["multiclass_nll"],
                f["auroc_correct_positive"],
            ],
        )
        t = g["distribution_calibration"]["in_domain"]
        order = next(
            x
            for x in report["order_stability"]
            if x["model_id"] == name and x["domain"] == domain
        )
        rows.append(
            dict(
                model=folder,
                domain=domain,
                accuracy=y.mean(),
                Brier=b.mean(),
                NLL=n.mean(),
                ECE10=f["ece"]["equal_width_10"],
                AUROC=f["auroc_correct_positive"],
                AURC=f["aurc_lower_is_better"],
                TS_Brier=t["held_out_multiclass_brier"],
                TS_NLL=t["held_out_multiclass_nll"],
                cross_NLL=g["distribution_calibration"]["cross_domain"][
                    "held_out_multiclass_nll"
                ],
                wrong95=int(((s >= 0.95) & (y == 0)).sum()),
                risk80=f["risk_at_80pct_coverage"],
                agreement=order["canonical_vs_reversed_agreement"],
            )
        )
summary = {}
for folder in models:
    a = [r for r in rows if r["model"] == folder]
    summary[folder] = {
        k: (np.sum if k == "wrong95" else np.mean)([r[k] for r in a])
        for k in a[0]
        if k not in ["model", "domain"]
    }
    print(folder, summary[folder])
    rows.append(dict(model=folder, domain="macro", **summary[folder]))
write("three-models.csv", rows)
result = []
for i, j in [(0, 1), (1, 2), (0, 2)]:
    left, right = models[i], models[j]
    a, b = np.array(acc[left]), np.array(acc[right])
    print(left, right, "wins/losses", sum(a > b), sum(b > a))
    delta = np.mean(draws[left], axis=0) - np.mean(draws[right], axis=0)
    for col, k in enumerate(["accuracy", "Brier", "NLL", "ECE10", "AUROC"]):
        v = delta[:, col]
        l, h = np.nanquantile(v, [0.025, 0.975])
        result.append(
            dict(
                first=left,
                second=right,
                metric=k,
                first_minus_second=summary[left][k] - summary[right][k],
                lower=l,
                upper=h,
                valid_draws=np.isfinite(v).sum(),
            )
        )
write("paired-intervals.csv", result)
