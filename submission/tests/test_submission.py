"""Check the release against prompt builders and independently computed metrics."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from jevstudy.adapters.jev_api import build_choice_payload
from jevstudy.adapters.qwen_local import choice_prompt, run_one_qwen
from jevstudy.metrics import auroc, brier_multiclass, ece, nll
from analysis.export import statistics_for
from reproduce import score


class SubmissionTests(unittest.TestCase):
    def test_statistics_with_ties(self):
        rows = []
        for p, y in [(.5, 1), (.6, 0), (.6, 1), (1., 0), (.82, 1)]:
            rows.append(dict(option_probabilities={"A": p, "B": 1-p}, answer_key="A",
                             correct=y, gold_key="A" if y else "B"))
        values = score(statistics_for(rows, "test", "fixture", "raw", 1))
        dist = [r["option_probabilities"] for r in rows]
        gold = [r["gold_key"] for r in rows]
        prob = [p["A"] for p in dist]
        label = [r["correct"] for r in rows]
        self.assertAlmostEqual(values["nll"], nll(dist, gold))
        self.assertAlmostEqual(values["brier"], brier_multiclass(dist, gold))
        self.assertAlmostEqual(values["ece_pct"], 100 * ece(prob, label))
        self.assertAlmostEqual(values["auroc"], auroc(prob, label))

    def test_prompt_templates(self):
        prompts = ROOT / "prompts"
        item = dict(item_id="fixture", domain="test", split="test", gold_key="B",
                    question="{question}", option_order=list("ABCD"),
                    options={k: "{option " + k + "}" for k in "ABCD"})
        cfg = json.loads((ROOT / "configs/study.json").read_text())
        payload = build_choice_payload(item, cfg["models"]["jev"]["model_id"])
        self.assertEqual(payload, json.loads((prompts / "jev.json").read_text()))
        self.assertEqual(choice_prompt(item), (prompts / "fixed.txt").read_text().strip())

        class FakeModel:
            model_id, revision = "fixture", "fixture"
            seen = []

            def score_labels(self, prompt, keys):
                return {k: float(k == "B") for k in keys}, 12

            def generate_text(self, prompt, **kwargs):
                self.seen.append(prompt)
                return ("FINAL: B" if kwargs["thinking"] else "0.8", 12, 3)

        model = FakeModel()
        run_one_qwen(item, model, "fixture", sample_count=5)
        self.assertEqual(model.seen[0], (prompts / "self_report.txt").read_text().strip().replace("{a}", "B"))
        self.assertEqual(model.seen[1], (prompts / "reasoning.txt").read_text().strip())
