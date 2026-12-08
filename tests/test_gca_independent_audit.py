"""Failure-focused checks for the independent, model-free GCA audit."""
import copy
import importlib.util
import math
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "scripts/audit_gca_smoke_independent.py"
spec = importlib.util.spec_from_file_location("independent_gca_audit", path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def fixture(invalid_global=False):
    labels = audit.LABELS
    ids = dict(zip(labels, range(10)))
    logits = {key: 0. for key in labels}
    if not invalid_global:
        logits["A"] = 5.
    mass = .9 if invalid_global else .999
    normalizer = math.log(math.fsum(math.exp(value) for value in logits.values()) / mass)
    weights = {key: math.exp(value) for key, value in logits.items()}
    denom = math.fsum(weights.values())
    grid = [[1, 32, 32]] * 10
    mapping = dict(zip(labels[:-1], (f"image{i}" for i in range(9))))
    greedy_logit = normalizer + math.log(.1) if invalid_global else 5.
    result = {"label_logits": logits, "label_logprobs": {k: v - normalizer for k, v in logits.items()},
              "label_probabilities": {k: v / denom for k, v in weights.items()}, "label_token_ids": ids,
              "candidate_label_map": mapping, "full_vocab_logsumexp": normalizer,
              "label_mass": mass, "label": "A", "greedy_token_id": 99 if invalid_global else ids["A"],
              "greedy_logit": greedy_logit, "greedy_logprob": greedy_logit - normalizer,
              "greedy_is_allowed": not invalid_global, "greedy_token": "bad" if invalid_global else "A",
              "format_guard_passed": not invalid_global, "image_count": 10, "image_grid_thw": grid,
              "spatial_merge_size": 2, "visual_tokens_per_image": [256] * 10, "visual_tokens": 2560,
              "input_tokens": 2700, "actual_prompt_sha256": "test-prompt",
              "scoring_position": "first answer token after generation prefix", "top_logprobs_truncation": False}
    return result, mapping, grid, ids


class IndependentAuditChecks(unittest.TestCase):
    def validate(self, result=None, invalid_global=False):
        original, mapping, grids, ids = fixture(invalid_global)
        return audit.score_check(result if result is not None else original, mapping, grids, ids, "test-prompt")

    def test_real_format_failure_is_valid_data_but_cannot_authorize_a_swap(self):
        probs, passed = self.validate(invalid_global=True)
        self.assertFalse(passed)
        group = {"incumbent_id": "image0", "challenger_ids": [f"image{i}" for i in range(1, 9)],
                 "orders": {"forward": [f"image{i}" for i in range(9)],
                            "reverse": [f"image{i}" for i in reversed(range(9))]}}
        selected, reason, _ = audit.pool_group(group, {order: (probs, passed) for order in audit.ORDERS})
        self.assertIsNone(selected)
        self.assertEqual(reason, "answer_format_guard")

    def test_corrupted_numerics_identity_grid_and_normalizer_fail(self):
        original, _, _, _ = fixture()
        for mutate in [
            lambda r: r["label_logprobs"].__setitem__("A", float("nan")),
            lambda r: r.__setitem__("full_vocab_logsumexp", r["full_vocab_logsumexp"] + .1),
            lambda r: r["candidate_label_map"].__setitem__("A", "wrong-image"),
            lambda r: r.__setitem__("greedy_is_allowed", False),
            lambda r: r.__setitem__("image_grid_thw", [[1, 34, 32]] * 10),
            lambda r: r.__setitem__("input_tokens", 8193),
        ]:
            changed = copy.deepcopy(original)
            mutate(changed)
            with self.assertRaises(audit.AuditError):
                self.validate(changed)

    def test_identity_pooling_uses_images_after_position_reversal(self):
        ids = [f"image{i}" for i in range(9)]
        group = {"incumbent_id": ids[0], "challenger_ids": ids[1:],
                 "orders": {"forward": ids, "reverse": ids[::-1]}}
        forward = dict.fromkeys(audit.LABELS, 0.)
        reverse = dict.fromkeys(audit.LABELS, 0.)
        forward["B"], reverse["H"] = 1., 1.
        selected, reason, _ = audit.pool_group(group, {"forward": (forward, True), "reverse": (reverse, True)})
        self.assertEqual(selected, ids[1])
        self.assertEqual(reason, "unique_pooled_challenger")
        with self.assertRaises(audit.AuditError):
            audit.pool_group(group, {"forward": (forward, True)})

    def test_known_positive_ap_keeps_unjudged_separate_from_explicit_negatives(self):
        value = audit.metrics(["p", "n", "q"] + [f"u{i}" for i in range(7)], ["p", "q"], ["n"])
        self.assertAlmostEqual(value["ap10"], 5 / 6)
        self.assertEqual(value["explicit_negative_rate10"], .1)
        self.assertEqual(value["unjudged_rate10"], .7)

    def test_duplicate_json_keys_and_nonfinite_numbers_fail(self):
        for text in ['{"A":1,"A":2}', '{"A":NaN}']:
            with self.assertRaises(audit.AuditError):
                audit.decode(text)


if __name__ == "__main__":
    unittest.main()
