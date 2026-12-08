"""Outcome-free correctness checks for new broader-candidate analysis.

Synthetic labels below test metric denominators and candidate/score alignment.
They are not model results and never alter the frozen development artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_candidate_breadth as breadth


def names(count: int) -> list[str]:
    return [f"image_{i:03d}" for i in range(count)]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def alignment_fixture(root: Path, corruption: str) -> Path:
    """Enough synthetic complete families to reach the real alignment gate."""
    out = root / "results/breadth_development"
    out.mkdir(parents=True)
    protocol = out / "protocol.json"
    protocol.write_text("{}\n")
    candidates = names(100)
    originals, expanded, new = [], [], []
    for family in range(36):
        for wording in range(6):
            qid = f"{family:02d}_{wording}"
            old = {
                "query_id": qid,
                "intent_id": f"intent_{family}",
                "reference_group": f"component_{family}",
                "candidate_ids": candidates[:20],
                "scores": [[.5, .5, .5] for _ in range(20)],
                "positives": [candidates[0], candidates[99]],
                "negatives": [candidates[49]],
            }
            originals.append(old)
            expanded.append({
                "query_id": qid,
                "candidate_ids": candidates.copy(),
                "positive_candidates": old["positives"].copy(),
                "negative_candidates": old["negatives"].copy(),
            })
            new.append({
                "query_id": qid,
                "intent_id": old["intent_id"],
                "reference_group": old["reference_group"],
                "candidate_ids": candidates[20:50].copy(),
                "scores": [.5 for _ in range(30)],
            })
    if corruption == "original_prefix":
        ids = expanded[0]["candidate_ids"]
        ids[0], ids[1] = ids[1], ids[0]
    elif corruption == "novel_score_order":
        ids = new[0]["candidate_ids"]
        ids[0], ids[1] = ids[1], ids[0]
    elif corruption == "expanded_labels":
        expanded[0]["positive_candidates"] = [candidates[0]]
    else:
        raise ValueError("Unknown fixture corruption")
    write_rows(root / "results/development_full/model_scores.jsonl", originals)
    write_rows(out / "coverage/top100_manifest.jsonl", expanded)
    new_path = out / "novel_scores.jsonl"
    write_rows(new_path, new)
    provenance = {
        "merged_cache_sha256": breadth.sha(new_path),
        "actual_judgment_count": 6480,
        "input_count": 216,
        "protocol_sha256": breadth.sha(protocol),
    }
    new_path.with_suffix(".jsonl.provenance.json").write_text(json.dumps(provenance))
    return out


class BroaderCandidateMetricsTests(unittest.TestCase):
    def test_fifty_pool_keeps_absent_positive_in_ap_denominator(self):
        candidates = names(50)
        positives = {candidates[0], candidates[2], "outside_the_shortlist"}
        measured = breadth.metrics(candidates, candidates, positives, {candidates[1]})
        # Positive ranks 1 and 3; the third known positive is absent. It still
        # contributes to the AP/recall denominator rather than disappearing.
        self.assertAlmostEqual(measured["ap10"], (1 + 2 / 3) / 3)
        self.assertAlmostEqual(measured["shortlist_positive_recall"], 2 / 3)
        self.assertAlmostEqual(measured["shortlist_ap10_ceiling"], 2 / 3)
        self.assertEqual(measured["shortlist_hit"], 1.)
        self.assertAlmostEqual(measured["explicit_negative_rate10"], .1)
        self.assertAlmostEqual(measured["unjudged_rate10"], .7)

    def test_ap_denominator_caps_at_ten_and_empty_pools_remain_zero(self):
        candidates = names(50)
        many_positives = set(candidates[:12]) | {"outside"}
        perfect = breadth.metrics(candidates, candidates, many_positives, set())
        self.assertEqual(perfect["ap10"], 1.)
        self.assertEqual(perfect["shortlist_ap10_ceiling"], 1.)
        empty = breadth.metrics(candidates, candidates, {"outside"}, set())
        for key in ("ap10", "shortlist_hit", "shortlist_positive_recall", "shortlist_ap10_ceiling"):
            self.assertEqual(empty[key], 0.)

    def test_valid_reordering_preserves_fifty_candidates_but_cannot_add_or_drop(self):
        candidates = names(50)
        reversed_order = list(reversed(candidates))
        measured = breadth.metrics(reversed_order, candidates, {candidates[0]}, set())
        self.assertEqual(measured["ap10"], 0.)
        for invalid in (
            candidates[:-1],
            candidates[:-1] + ["foreign_candidate"],
            candidates[:-1] + [candidates[0]],
        ):
            with self.subTest(invalid_tail=invalid[-2:]):
                with self.assertRaises(ValueError):
                    breadth.metrics(invalid, candidates, {candidates[0]}, set())

    def test_duplicate_query_records_are_not_silently_overwritten(self):
        with self.assertRaisesRegex(ValueError, "Duplicate query"):
            breadth.keyed([{"query_id": "same"}, {"query_id": "same"}])


class BroaderCandidateAlignmentTests(unittest.TestCase):
    def assert_alignment_rejected(self, corruption: str, message: str) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = alignment_fixture(root, corruption)
            # Protocol integrity has its own production guard. Bypass only
            # that guard to isolate candidate/label alignment with tiny mocks.
            with patch.object(breadth, "ROOT", root), patch.object(
                breadth, "verify_protocol", return_value={"bootstrap_replicates": 10, "seed": 586}
            ), patch.object(sys, "argv", ["analyze_candidate_breadth.py", "--directory", str(directory)]):
                with self.assertRaisesRegex(ValueError, message):
                    breadth.main()
            self.assertFalse((directory / "analysis_summary.json").exists())

    def test_changed_original_prefix_is_rejected_before_analysis(self):
        self.assert_alignment_rejected("original_prefix", "Old top20")

    def test_permuted_novel_score_alignment_is_rejected_before_analysis(self):
        self.assert_alignment_rejected("novel_score_order", "newly scored")

    def test_changed_positive_denominator_is_rejected_before_analysis(self):
        self.assert_alignment_rejected("expanded_labels", "source labels")


if __name__ == "__main__":
    unittest.main()
