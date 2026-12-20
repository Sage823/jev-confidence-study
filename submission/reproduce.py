"""Build the V4 paper tables offline from aggregate statistics. No model calls."""
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "tables"
CONFIG = json.loads((ROOT / "configs/study.json").read_text())
MODELS = ("jev", "q32", "q8")
NAME = {key: val["model_id"].split("/")[-1] for key, val in CONFIG["models"].items()}


def select(file, **filters):
    with (ROOT / (file + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return [r for r in csv.DictReader(stream)
                if all(r[k] == str(v) for k, v in filters.items())]


def one(file, **filters):
    rows = select(file, **filters)
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {file} {filters}, got {len(rows)}")
    return rows[0]


def export(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def close(actual, expected):
    if not math.isclose(actual, float(expected), abs_tol=1e-9):
        raise ValueError(f"Aggregate mismatch: {actual} versus {expected}")


def score(row):
    """ECE uses signed residual sums in ten bins. Wins and pairs count twice for ties."""
    n = int(row["n"])
    ece = sum(abs(float(row[f"residual_{i}"])) for i in range(10)) / n
    return dict(accuracy_pct=100*int(row["correct"])/n,
                confidence_pct=100*float(row["sum_conf"])/n, ece_pct=100*ece,
                nll=float(row["sum_nll"])/n, brier=float(row["sum_brier"])/n,
                auroc=int(row["wins_x2"])/int(row["pairs_x2"]))


def fixed():
    native, fitted, domains, bands, reversal, shared = [], [], [], [], [], []
    for m in MODELS:
        for fit in ("raw", "cross_domain", "in_domain"):
            rows = select("aggregates/fixed_stats", model=m, fit=fit)
            assert len(rows) == 5 and sum(int(r["n"]) for r in rows) == 4500
            scores = [score(r) for r in rows]
            macro = {k: fmean(v[k] for v in scores) for k in scores[0]}
            reviews = [r for r in select("analysis/review", model=m, fit=fit) if r["domain"] != "macro"]
            assert len(reviews) == 5
            for row, value in zip(rows, scores):
                d = row["domain"]
                q = next(x for x in reviews if x["domain"] == d)
                close(value["ece_pct"]/100, q["ece"])
                close(value["auroc"], q["auc"])
                close(value["accuracy_pct"]/100, q["acc"])
                close(value["confidence_pct"]/100, q["confidence"])
                if fit == "raw":
                    domains.append(dict(model=NAME[m], task=d, n=row["n"], **value))
                else:
                    ts = one("analysis/temperature", model=m, fit=fit, domain=d)
                    for metric in ("nll", "brier"):
                        close(value[metric], ts[metric])
            wrong = sum(int(x["n"]) - int(x["correct"]) for x in rows)
            found = sum(int(q["caught"]) for q in reviews)
            close(wrong, sum(int(q["errors"]) for q in reviews))
            risk = fmean((int(q["errors"])-int(q["caught"])) / (int(q["n"])*.8) for q in reviews)
            close(risk, fmean(float(q["risk"]) for q in reviews))
            values = dict(model=NAME[m], **macro, risk80_pct=100*risk, errors=wrong,
                          reviews=900, caught=found, recall_pct=100*found/wrong)
            if fit == "raw":
                native.append(values)
            if m != "jev" or fit == "raw":
                fitted.append(dict(fit=fit, **values))

        bins = select("aggregates/bands", model=m)
        assert sum(int(r["n"]) for r in bins) == 4500
        assert sum(int(r["wrong"]) for r in bins) == native[-1]["errors"]
        for r in bins:
            n = int(r["n"])
            bands.append(dict(model=NAME[m], lower=r["lower"], upper=r["upper"],
                              upper_inclusive=float(r["upper"]) == 1, n=n, wrong=r["wrong"],
                              implied_error_pct=100*(1-float(r["sum_score"])/n) if n else "",
                              actual_error_pct=100*int(r["wrong"])/n if n else ""))
        rev = [r for r in select("analysis/order", model=m) if r["domain"] != "all"]
        n, lost, fixed_n, switches = [sum(int(r[k]) for r in rev) for k in
                                       ("n", "lost", "fixed", "wrong_to_wrong")]
        assert n == 1000
        reversal.append(dict(model=NAME[m], n=n, lost=lost, fixed=fixed_n, wrong_to_wrong=switches,
                             flips_pct=100*(lost+fixed_n+switches)/n, delta_pp=100*(fixed_n-lost)/n))
        same = [r for r in select("analysis/agreement", model=m) if r["domain"] != "macro"]
        errors = one("analysis/shared", model=m)
        shared.append(dict(model=NAME[m], identical=sum(int(r["n"]) for r in same),
                           identical_wrong=sum(int(r["wrong"]) for r in same),
                           identical_ece_pct=100*fmean(float(r["ece"]) for r in same),
                           identical_auroc=fmean(float(r["auc"]) for r in same),
                           shared_wrong=errors["shared_errors"], shared_caught=errors["caught"]))
    for filename, values in [("01_native", native), ("02_bands", bands), ("03_reversal", reversal),
                             ("05_temperature", fitted), ("07_domains", domains), ("controls", shared)]:
        export(filename, values)
    return native, shared


def sampling():
    signals, votes = [], []
    for m in MODELS:
        rows = select("aggregates/signals", model=m, cohort="shared")
        keys = ("native_probability", "entropy_confidence", "self_report",
                "vote_share_5", "vote_share_10", "vote_share_20")
        signals.append(dict(model=NAME[m], n=sum(int(r["n"]) for r in rows),
                            **{k: fmean(float(r[k]) for r in rows) if rows[0][k] else "" for k in keys}))
        if m == "jev":
            continue
        for n in (5, 10, 20):
            r = one("aggregates/matched", model=m, parser="normalized", comparison="both",
                    budget=n, matched_through=20, domain="macro")
            votes.append(dict(model=NAME[m], draws=n, n=r["n"], fixed_pct=100*float(r["fixed"]),
                              vote_pct=100*float(r["vote"]), agreement_auroc=r["consistency"]))
    export("04_signals", signals)
    export("voting", votes)
    return signals, votes


def resources():
    datasets = [dict(task=k, repository=v["repo"], revision=v["revision"],
                     calibration=v["n_calibration"], test=v["n_test"])
                for k, v in CONFIG["datasets"].items()]
    export("06_datasets", datasets)
    usage = []
    for stage in ("fixed", "sampling"):
        for m in (MODELS if stage == "fixed" else MODELS[1:]):
            r = (one("aggregates/fixed_usage", model=m) if stage == "fixed" else
                 one("aggregates/vllm", model=m, split="all", budget=20))
            usage.append(dict(model=NAME[m], stage=stage, records=r.get("n", r.get("attempts")),
                              input_tokens=int(r["input_tokens"]), output_tokens=int(r["output_tokens"])))
    total = {k: sum(int(r[k]) for r in usage) for k in ("records", "input_tokens", "output_tokens")}
    export("08_tokens", usage + [dict(model="Total", stage="all", **total)])
    cost = CONFIG["models"]["jev"]["usd_per_million_input"] * usage[0]["input_tokens"] / 1e6
    print(f'Input {total["input_tokens"]:,} | output {total["output_tokens"]:,} | estimated Jev USD {cost:.4f}')
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only", action="store_true", help="No third-party imports")
    parser.add_argument("--new-run", action="store_true", help="Skip checks against the historical results")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    native, controls = fixed()
    signals, votes = sampling()
    total = resources()
    if not args.new_run:
        for k, expected in [("accuracy_pct", [86.60, 81.50, 75.56]), ("ece_pct", [3.10, 14.11, 20.65]),
                            ("caught", [327, 394, 436]), ("errors", [564, 804, 1073])]:
            assert [round(r[k], 2) for r in native] == expected, k
        assert [int(r["shared_caught"]) for r in controls] == [180, 127, 110]
        assert all((r["identical"], r["identical_wrong"], int(r["shared_wrong"])) == (3310,195,321)
                   for r in controls)
        assert all(r["n"] == 684 for r in signals) and all(int(r["n"]) == 688 for r in votes)
        assert total == dict(records=80700, input_tokens=11974878, output_tokens=43417720)
    for x in native:
        print(f'{x["model"]:14} accuracy {x["accuracy_pct"]:.2f}%  ECE {x["ece_pct"]:.2f}%  '
              f'AUROC {x["auroc"]:.3f}  error recall {x["recall_pct"]:.2f}%')
    if not args.tables_only:
        subprocess.run([sys.executable, str(ROOT / "analysis/plot.py")], check=True, cwd=ROOT)
    print("Results saved under results/")


if __name__ == "__main__":
    main()
