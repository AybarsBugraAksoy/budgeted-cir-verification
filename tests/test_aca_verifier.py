import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aca_verifier import LABELS, answer_token_ids, candidate_order, validate_result
import run_aca_pairwise_pilot as driver


def result(other_mass=0.01):
    logits = dict(zip(LABELS, [2., 1., 0., -1., -2.]))
    total = sum(math.exp(v) for v in logits.values())
    full_total = total / (1 - other_mass)
    mass = total / full_total
    return {
        "label": "A", "label_logits": logits,
        "label_logprobs": {k: v - math.log(full_total) for k, v in logits.items()},
        "full_vocab_logsumexp": math.log(full_total),
        "label_probabilities": {k: math.exp(v) / total for k, v in logits.items()},
        "label_mass": mass, "label_token_ids": {k: ord(k) for k in LABELS},
        "greedy_token_id": ord("A") if other_mass < .5 else 1000,
        "format_guard_passed": mass >= .9 and other_mass < .5,
        "image_count": 3, "image_grid_thw": [[1, 32, 32]] * 3,
        "scoring_position": "first answer token after generation prefix",
        "top_logprobs_truncation": False,
        "candidate_label_map": {"A": "challenger", "B": "incumbent"},
    }


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, values, skip_special_tokens=False):
        return "".join(chr(x) for x in values)


class PairwiseVerifierContracts(unittest.TestCase):
    def test_all_five_labels_require_exact_contextual_token_boundaries(self):
        self.assertEqual(set(answer_token_ids(CharacterTokenizer(), "prefix:")), set(LABELS))
        class Broken(CharacterTokenizer):
            def encode(self, text, add_special_tokens=False):
                return [999] if text == "prefix:A" else super().encode(text, add_special_tokens)
        with self.assertRaisesRegex(ValueError, "actual answer boundary"):
            answer_token_ids(Broken(), "prefix:")

    def test_five_label_normalization_does_not_hide_low_full_vocabulary_mass(self):
        low = result(.8)
        self.assertAlmostEqual(sum(low["label_probabilities"].values()), 1.)
        self.assertFalse(low["format_guard_passed"])
        validate_result(low, .9)
        invalid = copy.deepcopy(low)
        invalid["format_guard_passed"] = True
        with self.assertRaisesRegex(ValueError, "format guard"):
            validate_result(invalid, .9)

    def test_missing_labels_and_inconsistent_logits_cannot_be_filled_in(self):
        missing = result()
        del missing["label_logits"]["U"]
        with self.assertRaisesRegex(ValueError, "Missing actual five-label"):
            validate_result(missing, .9)
        wrong = result()
        wrong["label_logprobs"]["A"] -= .1
        with self.assertRaisesRegex(ValueError, "inconsistent normalizers"):
            validate_result(wrong, .9)

    def test_actual_full_vocabulary_normalizer_rejects_uniform_logprob_tampering(self):
        wrong = result()
        for k in LABELS:
            wrong["label_logprobs"][k] -= .05
        wrong["label_mass"] = sum(math.exp(v) for v in wrong["label_logprobs"].values())
        with self.assertRaisesRegex(ValueError, "actual full-vocabulary logsumexp"):
            validate_result(wrong, .9)

    def test_reversing_candidate_order_reverses_actual_photo_identity(self):
        item = {"order": "challenger_first", "challenger_id": "challenger",
                "incumbent_id": "incumbent", "challenger_image": "/tmp/new.jpg",
                "incumbent_image": "/tmp/old.jpg"}
        a, b = candidate_order(item)
        self.assertEqual((a[0], b[0]), ("challenger", "incumbent"))
        item["order"] = "incumbent_first"
        a, b = candidate_order(item)
        self.assertEqual((a[0], b[0]), ("incumbent", "challenger"))

    def test_journal_rejects_duplicates_foreign_inputs_and_partial_tails(self):
        item = {"query_id": "q", "challenger_id": "challenger", "incumbent_id": "incumbent",
                "criterion": "requested_change", "order": "challenger_first",
                "challenger_image": "/tmp/new.jpg", "incumbent_image": "/tmp/old.jpg"}
        record = {**item, "run_fingerprint": "fp", "input_fingerprint": driver.frozen.fingerprint(item), "result": result()}
        intended = {driver.key(item): item}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "journal.jsonl"
            path.write_text(json.dumps(record) + "\n")
            self.assertEqual(len(driver.load_journal(path, "fp", intended, .9)), 1)
            path.write_text((json.dumps(record) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                driver.load_journal(path, "fp", intended, .9)
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "Incomplete journal tail"):
                driver.load_journal(path, "fp", intended, .9)
            path.write_text(json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "foreign"):
                driver.load_journal(path, "different", intended, .9)


if __name__ == "__main__":
    unittest.main()
