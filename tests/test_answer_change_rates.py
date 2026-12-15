"""Synthetic JSONL inputs for the answer-change report."""

import json
import tempfile
import unittest
from pathlib import Path

from analysis.answer_change_rates import load_dna


class AnswerChangeTests(unittest.TestCase):
    def load(self, *rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            with path.open("w") as stream:
                for condition, answer in rows:
                    record = {"condition": condition, "example_id": "item-1",
                              "output": {"raw": answer}, "ground_truth": {"answer": "blue"}}
                    print(json.dumps(record), file=stream)
            return load_dna(path, {"reference", "comparison"})

    def test_duplicate_within_condition_is_rejected(self):
        for answer in ("blue", "red"):
            with self.subTest(answer=answer):
                with self.assertRaisesRegex(ValueError, r"records\.jsonl.*duplicate.*reference.*item-1"):
                    self.load(("reference", "blue"), ("comparison", "blue"), ("reference", answer))

    def test_same_id_across_conditions_is_valid(self):
        by, labels = self.load(("reference", "blue"), ("comparison", "blue"))
        self.assertEqual(labels, ["blue"])
        self.assertEqual(by["reference"]["item-1"], ("blue", True))
        self.assertEqual(by["comparison"], by["reference"])

    def test_duplicates_outside_selected_conditions_are_ignored(self):
        by, _ = self.load(("other", "blue"), ("reference", "blue"), ("other", "red"))
        self.assertEqual(by, {"reference": {"item-1": ("blue", True)}})
