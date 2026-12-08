import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from gca_verifier import CANDIDATE_LABELS, LABELS, answer_token_ids, candidate_order, messages, validate_result
import run_gca_setwise_pilot as driver


def actual_support(invalid_greedy=False):
    if invalid_greedy:
        logits = {k: math.log(.0905) for k in LABELS}
        normalizer, greedy_logit, greedy_id = 0., math.log(.095), 1000
    else:
        logits = {k: 3. - index for index, k in enumerate(LABELS)}
        normalizer = math.log(sum(math.exp(v) for v in logits.values()) / .99)
        greedy_logit, greedy_id = logits["A"], ord("A")
    logprobs = {k: v - normalizer for k, v in logits.items()}
    conditional_total = sum(math.exp(v) for v in logits.values())
    return {
        "label": "A", "label_logits": logits, "label_logprobs": logprobs,
        "full_vocab_logsumexp": normalizer,
        "label_probabilities": {k: math.exp(v) / conditional_total for k, v in logits.items()},
        "label_mass": sum(math.exp(v) for v in logprobs.values()),
        "label_token_ids": {k: ord(k) for k in LABELS},
        "greedy_token_id": greedy_id, "greedy_logit": greedy_logit,
        "greedy_logprob": greedy_logit - normalizer,
        "greedy_is_allowed": not invalid_greedy, "format_guard_passed": not invalid_greedy,
        "image_count": 10, "image_grid_thw": [[1, 32, 32]] * 10,
        "scoring_position": "first answer token after generation prefix", "top_logprobs_truncation": False,
        "candidate_label_map": dict(zip(CANDIDATE_LABELS, [f"c{i}" for i in range(9)])),
    }


def context():
    ids = [f"c{i}" for i in range(9)]
    return {"query_id": "q", "group_id": "g0", "order": "forward",
            "candidate_order": ids, "candidate_images": {cid: f"/tmp/{cid}.jpg" for cid in ids},
            "candidate_label_map": dict(zip(CANDIDATE_LABELS, ids)),
            "incumbent_id": ids[0], "challenger_ids": ids[1:],
            "reference_image": "/tmp/ref.jpg", "instruction": "Make the red objects blue, keep their count."}


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False): return [ord(c) for c in text]
    def decode(self, values, skip_special_tokens=False): return "".join(chr(x) for x in values)


class GCAActualEvidenceContracts(unittest.TestCase):
    def test_ten_labels_validate_actual_answer_boundary(self):
        self.assertEqual(set(answer_token_ids(CharacterTokenizer(), "prefix:")), set(LABELS))
        class Broken(CharacterTokenizer):
            def encode(self, text, add_special_tokens=False):
                return [999] if text == "prefix:I" else super().encode(text, add_special_tokens)
        with self.assertRaisesRegex(ValueError, "actual answer boundary"):
            answer_token_ids(Broken(), "prefix:")

    def test_high_mass_does_not_allow_invalid_global_greedy_token(self):
        result = actual_support(True)
        self.assertGreater(result["label_mass"], .9)
        self.assertAlmostEqual(sum(result["label_probabilities"].values()), 1.)
        validate_result(result, .9)
        result["format_guard_passed"] = True
        with self.assertRaisesRegex(ValueError, "BOTH"):
            validate_result(result, .9)

    def test_full_normalizer_rejects_uniform_logprob_tampering(self):
        result = actual_support()
        for k in LABELS: result["label_logprobs"][k] -= .03
        result["label_mass"] = sum(math.exp(v) for v in result["label_logprobs"].values())
        with self.assertRaisesRegex(ValueError, "full-vocabulary logsumexp"):
            validate_result(result, .9)

    def test_recorded_global_greedy_must_match_actual_label_logits(self):
        result = actual_support()
        result["greedy_token_id"] = ord("B")
        with self.assertRaisesRegex(ValueError, "actual label argmax"):
            validate_result(result, .9)

    def test_ten_photos_and_original_instruction_with_symmetric_candidate_roles(self):
        item = context()
        prompt = {"system_prompt": "Evaluate all candidates symmetrically."}
        actual = messages(item, prompt)
        content = actual[1]["content"]
        self.assertEqual(sum(x["type"] == "image" for x in content), 10)
        self.assertIn(item["instruction"], content[-1]["text"])
        self.assertNotIn("incumbent", json.dumps(actual).lower())
        item["candidate_order"].reverse()
        item["order"] = "reverse"
        item["candidate_label_map"] = dict(zip(CANDIDATE_LABELS, item["candidate_order"]))
        self.assertEqual(candidate_order(item)[0][0], "c8")
        item["candidate_label_map"]["A"] = "c0"
        with self.assertRaisesRegex(ValueError, "position labels"):
            candidate_order(item)

    def test_journal_rejects_metadata_tampering_duplicates_and_incomplete_tail(self):
        item = context()
        record = {**item, "run_fingerprint": "fp", "input_fingerprint": driver.frozen.fingerprint(item),
                  "result": actual_support()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "journal.jsonl"
            intended = {driver.key(item): item}
            path.write_text(json.dumps(record) + "\n")
            self.assertEqual(len(driver.load_journal(path, "fp", intended, .9)), 1)
            wrong = copy.deepcopy(record); wrong["instruction"] = "Changed after collection"
            path.write_text(json.dumps(wrong) + "\n")
            with self.assertRaisesRegex(ValueError, "actual original input"):
                driver.load_journal(path, "fp", intended, .9)
            path.write_text((json.dumps(record) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                driver.load_journal(path, "fp", intended, .9)
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "Incomplete journal tail"):
                driver.load_journal(path, "fp", intended, .9)


if __name__ == "__main__": unittest.main()
