import importlib.util
from pathlib import Path
import unittest


PATH = Path(__file__).resolve().parents[1] / "scripts/prepare_breadth_fresh_selection.py"
SPEC = importlib.util.spec_from_file_location("breadth_fresh_selection", PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class SupplementalSelectionTests(unittest.TestCase):
    def row(self, qid, component, *, eligible=False, exclusions=None):
        return {
            "query_id": f"query_{qid}", "normalized_query_id": qid,
            "component_id": component, "intent_id": f"intent_{component}",
            "eligible": eligible,
            "exclusions": [] if eligible else (exclusions or ["not_complete_six_current"]),
            "instruction": "Make this item green", "positive_candidates": ["positive"],
            "negative_candidates": ["negative"], "reference_signature": "reference",
        }

    def comparison(self, row, *, changed=False, positive=True, negative=True):
        return {"query_id": row["query_id"], "changed_ref": str(changed),
                "positive_set_unchanged": str(positive), "negative_set_unchanged": str(negative)}

    def test_component_information_excludes_related_rows_not_just_changed_row(self):
        a = self.row("00001", "observed", eligible=True)
        b = self.row("00002", "observed")
        c = self.row("00003", "changed")
        d = self.row("00004", "changed", exclusions=["reference_changed"])
        e = self.row("00005", "fresh")
        rows = [a, b, c, d, e]
        comparisons = [self.comparison(r, changed=(r is d)) for r in rows]
        kept, _, _ = MOD.screen(rows, comparisons)
        self.assertEqual([r["query_id"] for r in kept], [e["query_id"]])

    def test_label_changes_and_unmatched_comparisons_are_rejected(self):
        a, b, c = [self.row(f"0000{i}", f"fresh{i}") for i in range(1, 4)]
        comparisons = [self.comparison(a, positive=False), self.comparison(b, negative=False), self.comparison(c)]
        kept, _, _ = MOD.screen([a, b, c], comparisons)
        self.assertEqual([r["query_id"] for r in kept], [c["query_id"]])
        with self.assertRaises(ValueError):
            MOD.screen([a, b, c], comparisons[:-1])

    def test_representatives_are_input_order_invariant_one_per_component(self):
        rows = [self.row("00001", "a"), self.row("00002", "a"), self.row("00003", "b")]
        first = MOD.representatives(rows)
        second = MOD.representatives(list(reversed(rows)))
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)
        self.assertEqual({r["component_id"] for r in first}, {"a", "b"})


if __name__ == "__main__":
    unittest.main()
