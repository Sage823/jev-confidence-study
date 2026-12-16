import math
import unittest

from jevstudy.adapters.laya_local import (
    build_choice_request,
    prediction_from_response,
    run_one_laya,
)


def make_item(order=None):
    return {
        "item_id": "science:test:1",
        "domain": "sciq",
        "split": "test",
        "condition_id": "canonical_order",
        "question": "Which planet is known as the Red Planet?",
        "options": {"A": "Venus", "B": "Mars", "C": "Jupiter", "D": "Mercury"},
        "option_order": order or ["A", "B", "C", "D"],
        "gold_key": "B",
        "source": {"dataset": "sciq", "revision": "source-commit"},
    }


class FakeLayaEngine:
    model_id = "convaiinnovations/laya"
    revision = "model-commit"

    def __init__(self, probabilities=None, *, truncated=False):
        self.probabilities = probabilities or {"A": .02, "B": .87, "C": .07, "D": .04}
        self.truncated = truncated

    def predict(self, state, questions):
        return {
            "model": "laya-rl-agent",
            "answers": {
                "answer": {
                    "type": "choice",
                    "choice": "B",
                    "probabilities": self.probabilities,
                    "answer_confidence": self.probabilities["B"],
                }
            },
            "usage": {
                "input_tokens": 44,
                "output_tokens": 0,
                "state_tokens": 9,
                "state_tokens_dropped": 0,
                "truncated": self.truncated,
            },
        }


class LayaAdapterTests(unittest.TestCase):
    def test_choice_request_respects_option_order(self):
        state, questions = build_choice_request(make_item(["D", "C", "B", "A"]))

        self.assertEqual(state, "Which planet is known as the Red Planet?")
        criteria = questions["answer"]["criteria"]
        self.assertEqual(list(criteria), ["D", "C", "B", "A"])
        self.assertEqual(criteria["B"], "Mars")

    def test_response_is_normalized_and_raw_values_are_retained(self):
        item = make_item()
        state, questions = build_choice_request(item)
        raw = {"A": 2, "B": 8, "C": 5, "D": 5}
        response = FakeLayaEngine(raw).predict(state, questions)

        record = prediction_from_response(
            item, state, questions, response, 12.5, "run-1", engine=FakeLayaEngine())

        self.assertEqual(record["answer_key"], "B")
        self.assertEqual(record["raw_option_probabilities"], raw)
        self.assertAlmostEqual(record["option_probabilities"]["B"], .4)
        self.assertAlmostEqual(sum(record["option_probabilities"].values()), 1.0)
        self.assertAlmostEqual(record["signals"]["native_probability"], .4)
        self.assertEqual(record["correct"], 1)

    def test_invalid_choice_key_is_rejected(self):
        item = make_item()
        engine = FakeLayaEngine()
        state, questions = build_choice_request(item)
        response = engine.predict(state, questions)
        response["answers"]["answer"]["choice"] = "Z"

        with self.assertRaisesRegex(ValueError, "unknown choice key"):
            prediction_from_response(
                item, state, questions, response, 1.0, "run-1", engine=engine)

    def test_truncation_is_visible(self):
        record = run_one_laya(make_item(), FakeLayaEngine(truncated=True), "run-1")

        self.assertTrue(record["truncated"])
        self.assertEqual(record["state_tokens_dropped"], 0)
        self.assertEqual(record["model_revision"], "model-commit")

    def test_entropy_confidence_is_finite(self):
        record = run_one_laya(make_item(), FakeLayaEngine(), "run-1")

        self.assertTrue(math.isfinite(record["signals"]["entropy_confidence"]))
        self.assertGreaterEqual(record["signals"]["entropy_confidence"], 0)
        self.assertLessEqual(record["signals"]["entropy_confidence"], 1)


if __name__ == "__main__":
    unittest.main()
