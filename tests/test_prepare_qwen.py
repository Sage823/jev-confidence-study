import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jevstudy.adapters.qwen_local import TransformersQwenEngine, parse_final_choice, run_one_qwen
from jevstudy.prepare import freeze_dataset, normalize_row
from jevstudy.runner import run_items
from jevstudy.schema import read_jsonl, validate_records


class FakeQwen:
    model_id = "Qwen/Qwen3-8B"
    revision = "fixture-commit"

    def __init__(self):
        self.calls = []

    def score_labels(self, prompt, keys):
        self.calls.append(("score", prompt))
        return {key: (3.0 if key == "A" else 0.0) for key in keys}, 30

    def generate_text(self, prompt, *, thinking, sample, seed, max_new_tokens):
        self.calls.append(("generate", prompt, thinking, sample, seed))
        if sample:
            return "Reason. FINAL: A", 35, 5
        if "exactly one option letter" in prompt:
            return " B\n", 30, 2
        return "0.72", 34, 2


class PreparationAndQwenTests(unittest.TestCase):
    def test_five_source_shapes(self):
        rows = [
            ("sciq", {"question": "Q?", "distractor1": "a", "distractor2": "b",
                      "distractor3": "c", "correct_answer": "d"}),
            ("hellaswag", {"ctx": "A story", "endings": ["a", "b", "c", "d"], "label": "2"}),
            ("medmcqa", {"question": "Q?", "opa": "a", "opb": "b", "opc": "c",
                         "opd": "d", "cop": 1, "choice_type": "single"}),
            ("strategyqa", {"question": "Q?", "answer": True}),
            ("mmlu", {"question": "Q?", "choices": ["a", "b", "c", "d"], "answer": 2}),
        ]
        for dataset, row in rows:
            with self.subTest(dataset=dataset):
                item = normalize_row(dataset, row, "test", 0, 4901)
                self.assertIn(item["gold_key"], item["options"])
                self.assertEqual(len(item["options"]), 2 if dataset == "strategyqa" else 4)

    def test_freeze_keeps_order_pair_and_split_disjoint(self):
        def sciq(index):
            return {"question": f"Question {index}?", "distractor1": f"a{index}",
                    "distractor2": f"b{index}", "distractor3": f"c{index}",
                    "correct_answer": f"d{index}"}
        rows = [sciq(index) for index in range(8)]
        frozen = freeze_dataset("sciq", rows, rows, calibration_source_split="train",
                                test_source_split="train", revision="fixture-hash",
                                n_calibration=2, n_test=3, order_items=2, seed=5)
        self.assertEqual(len(frozen), 7)
        canonical = {item["item_id"]: item for item in frozen if item["condition_id"] == "canonical_order"}
        reversed_rows = [item for item in frozen if item["condition_id"] == "reversed_order"]
        self.assertEqual(len(reversed_rows), 2)
        for item in reversed_rows:
            self.assertEqual(item["option_order"], list(reversed(canonical[item["item_id"]]["option_order"])))
            self.assertEqual(item["gold_key"], canonical[item["item_id"]]["gold_key"])

    def test_hellaswag_identity_includes_source_video(self):
        first = {"ctx": "A story", "endings": ["a", "b", "c", "d"],
                 "label": "0", "source_id": "video-1", "ind": 2}
        second = {**first, "source_id": "video-2"}

        first_id = normalize_row("hellaswag", first, "validation", 0, 1)["item_id"]
        second_id = normalize_row("hellaswag", second, "validation", 1, 1)["item_id"]

        self.assertNotEqual(first_id, second_id)

    def test_qwen_keeps_base_answer_and_separates_samples(self):
        item = normalize_row("strategyqa", {"question": "Can fish fly?", "answer": False}, "test", 0, 1)
        item["split"] = "test"
        fake = FakeQwen()
        record = run_one_qwen(item, fake, "fixture-run", sample_count=5, seed=7)
        validate_records([record])
        self.assertEqual(record["answer_key"], "A")
        self.assertEqual(record["majority_vote_answers"]["5"], "A")
        self.assertEqual(record["signals"]["sample_consistency_5"], 1.0)
        self.assertEqual(record["input_tokens"], 30 + 34 + 5 * 35)
        self.assertEqual(record["output_tokens"], 2 + 5 * 5)
        self.assertIn("fixed as A", fake.calls[1][1])
        self.assertNotIn("Answer with exactly one option letter", fake.calls[1][1])

    def test_qwen_greedy_diagnostic_does_not_replace_fixed_answer(self):
        item = normalize_row("strategyqa", {"question": "Can fish fly?", "answer": False}, "test", 0, 1)
        item["split"] = "test"
        record = run_one_qwen(item, FakeQwen(), "fixture-run", sample_count=0, compare_greedy=True)
        self.assertEqual(record["answer_key"], "A")
        self.assertEqual(record["greedy_answer_key"], "B")
        self.assertEqual(record["self_report_probability"], 0.72)
        self.assertEqual(record["input_tokens"], 30 + 30 + 34)

    def test_qwen_ignores_final_markers_inside_thinking(self):
        self.assertEqual(parse_final_choice("<think>FINAL: A</think>\nFINAL: B", ["A", "B"]), "B")
        self.assertIsNone(parse_final_choice("<think>FINAL: A", ["A", "B"]))
        self.assertIsNone(parse_final_choice("<think>FINAL: A</think>", ["A", "B"]))

    def test_qwen_requires_one_token_without_changing_prompt_prefix(self):
        class Tokenizer:
            def encode(self, text, *, add_special_tokens):
                return {"prefixA": [1, 2, 3], "prefixB": [1, 4]}[text]

        engine = TransformersQwenEngine.__new__(TransformersQwenEngine)
        engine.tokenizer = Tokenizer()
        self.assertEqual(engine._continuation_tokens("prefix", [1, 2], ["A"]), {"A": 3})
        with self.assertRaisesRegex(ValueError, "continuation token"):
            engine._continuation_tokens("prefix", [1, 2], ["B"])

    def test_resume_keeps_original_run_id_and_skips_written_cases(self):
        items = [normalize_row("strategyqa", {"question": question, "answer": False}, "test", index, 1)
                 for index, question in enumerate(("Can fish fly?", "Can fish walk?"))]
        for item in items:
            item["split"] = "test"
        seen = []

        def infer(item, run_id):
            seen.append(item["item_id"])
            if len(seen) == 2:
                raise KeyboardInterrupt
            return run_one_qwen(item, FakeQwen(), run_id, sample_count=0)

        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            output = Path("runs/resumed")
            kwargs = {"model_name": FakeQwen.model_id, "configuration": {}, "infer": infer, "input_hash": "fixture"}
            with self.assertRaises(KeyboardInterrupt):
                run_items(items, output, **kwargs)
            metadata = run_items(items, output, **kwargs, resume=True)
            predictions = read_jsonl(output / "predictions.jsonl")
            self.assertEqual(seen, [items[0]["item_id"], items[1]["item_id"], items[1]["item_id"]])
            self.assertEqual(metadata["success_count"], 2)
            self.assertEqual({row["run_id"] for row in predictions}, {metadata["run_id"]})


if __name__ == "__main__":
    unittest.main()
