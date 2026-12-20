"""Check the published tables without requiring private predictions or GPUs."""

import csv
import unittest
from pathlib import Path


def table(name):
    with (Path(__file__).resolve().parents[1] / "analysis" / name).open(
        encoding="utf-8", newline=""
    ) as stream:
        return list(csv.DictReader(stream))


class ReportTableTests(unittest.TestCase):
    def test_identical_answers_have_identical_outcomes(self):
        rows = table("agreement.csv")
        for domain in {row["domain"] for row in rows}:
            group = [r for r in rows if r["domain"] == domain]
            self.assertEqual({r["model"] for r in group}, {"jev", "q32", "q8"})
            self.assertEqual(
                len({(r["n"], r["wrong"], r["accuracy"]) for r in group}), 1
            )
        macro = next(r for r in rows if r["domain"] == "macro")
        self.assertEqual((int(macro["n"]), int(macro["wrong"])), (3310, 195))
        for row in table("shared.csv"):
            self.assertEqual(int(row["shared_errors"]), 321)
            self.assertAlmostEqual(float(row["recall"]), int(row["caught"]) / 321)

    def test_review_changes_have_fixed_denominators(self):
        rows = table("review.csv")
        intervals = table("differences.csv")
        for model in ("jev", "q32", "q8"):
            group = [r for r in rows if r["model"] == model]
            macro = {r["fit"]: r for r in group if r["domain"] == "macro"}
            self.assertEqual(set(macro), {"raw", "in_domain", "cross_domain"})
            for fit, row in macro.items():
                domains = [
                    r for r in group if r["domain"] != "macro" and r["fit"] == fit
                ]
                self.assertEqual(sum(int(r["n"]) // 5 for r in domains), 900)
                self.assertEqual(row["errors"], macro["raw"]["errors"])
                self.assertEqual(row["acc"], macro["raw"]["acc"])
                self.assertEqual(
                    int(row["caught"]), sum(int(r["caught"]) for r in domains)
                )
            delta = int(macro["in_domain"]["caught"]) - int(macro["raw"]["caught"])
            interval = next(
                r
                for r in intervals
                if r["metric"] == "recall"
                and r["first"] == model + "-in_domain"
                and r["second"] == model + "-raw"
            )
            self.assertAlmostEqual(
                float(interval["delta"]), delta / int(macro["raw"]["errors"])
            )
