"""Failure-focused checks for the independent adaptive-depth auditor."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

path = Path(__file__).resolve().parents[1] / "scripts/audit_adaptive_depth.py"
spec = importlib.util.spec_from_file_location("independent_adaptive_depth", path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class IndependentAdaptiveDepthAudit(unittest.TestCase):
    def test_global_ranking_promotes_from_beyond_initial_twenty(self):
        ids = [f"i{i}" for i in range(50)]
        scores = [.5] * 50
        scores[21] = 1.
        small = audit.rank_and_measure(ids, scores, ["i21"], ["i1"], 20)
        large = audit.rank_and_measure(ids, scores, ["i21"], ["i1"], 30)
        self.assertEqual(small["ranking"], ids[:20])
        self.assertEqual(small["ap10"], 0.)
        self.assertEqual(large["ranking"][0], "i21")
        self.assertEqual(large["ap10"], 1.)
        self.assertEqual(large["explicit_negative_rate10"], .1)
        self.assertEqual(large["unjudged_rate10"], .8)

    def test_unjudged_candidates_are_never_treated_as_explicit_negatives(self):
        ids = [f"i{i}" for i in range(50)]
        result = audit.rank_and_measure(ids, [.5] * 50, ["outside"], ["i49"], 20)
        self.assertEqual(result["explicit_negative_rate10"], 0.)
        self.assertEqual(result["unjudged_rate10"], 1.)

    def test_ap_denominator_includes_positives_outside_shortlist(self):
        ids = [f"i{i}" for i in range(50)]
        result = audit.rank_and_measure(ids, [.5] * 50, ["i0", "outside"], [], 20)
        self.assertEqual(result["ap10"], .5)

    def test_invalid_cached_candidates_and_scores_are_rejected(self):
        ids = [f"i{i}" for i in range(50)]
        for bad_ids, bad_scores in [(ids[:-1], [.5] * 50), (["same"] * 50, [.5] * 50),
                                    (ids, [float("nan")] + [.5] * 49), (ids, [1.1] + [.5] * 49)]:
            with self.assertRaises(audit.AuditError):
                audit.rank_and_measure(bad_ids, bad_scores, ["i0"], [], 20)

    def test_ridge_scaler_is_derived_only_from_training_rows(self):
        train = np.array([[0., 7.], [1., 7.], [2., 7.]])
        target = np.array([[0., 0.], [1., 2.], [2., 4.]])
        fitted = audit.fit_ridge(train, target, 1.)
        np.testing.assert_allclose(fitted["mean"], [1., 7.])
        np.testing.assert_allclose(fitted["scale"], [np.sqrt(2 / 3), 1.])
        original = copy.deepcopy(fitted)
        audit.predict_ridge(fitted, [[10000., -10000.]])
        for field in fitted:
            np.testing.assert_array_equal(fitted[field], original[field])
        np.testing.assert_allclose(audit.predict_ridge(fitted, [[1., 7.]]), [[1., 2.]])

    def test_report_numeric_tampering_and_omitted_fields_are_rejected(self):
        reference = {"depth": 20, "metrics": [0., .5], "status": "retrospective"}
        audit.compare_tree(copy.deepcopy(reference), reference)
        changed = copy.deepcopy(reference)
        changed["metrics"][1] = .5001
        with self.assertRaises(audit.AuditError):
            audit.compare_tree(changed, reference)
        changed = copy.deepcopy(reference)
        del changed["status"]
        with self.assertRaises(audit.AuditError):
            audit.compare_tree(changed, reference)

    def test_nonfinite_or_duplicate_json_is_rejected(self):
        for text in ['{"a":1,"a":2}', '{"a":NaN}']:
            with self.assertRaises(audit.AuditError):
                audit.decode(text)

    def test_feature_boundary_accepts_only_first_twenty_verifier_scores(self):
        feature = audit.feature_values([.5] * 20, [1 - index / 100 for index in range(50)])
        self.assertEqual(len(feature), 12)
        self.assertAlmostEqual(feature[3], np.log(2))
        self.assertEqual(feature[-1], 1.)
        with self.assertRaises(audit.AuditError):
            audit.feature_values([.5] * 50, [1.] * 50)

    def test_group_folds_are_outcome_independent_and_balanced(self):
        components = [f"component{i}" for i in range(36)]
        assigned = audit.component_folds(components, 6, "outer")
        self.assertEqual(assigned, audit.component_folds(components[::-1], 6, "outer"))
        self.assertEqual([list(assigned.values()).count(index) for index in range(6)], [6] * 6)
        with self.assertRaises(audit.AuditError):
            audit.component_folds(["same", "same"], 2, "outer")

    def test_utility_ties_favor_the_cheaper_depth(self):
        self.assertEqual(audit.choose_depth([0., .005 / 3, 2 * .005 / 3, .005], .005)[0], 20)
        self.assertEqual(audit.choose_depth([0., 0., 0., 5e-13], 0.)[0], 20)
        self.assertEqual(audit.choose_depth([0., 0., 0., 2e-12], 0.)[0], 50)

    def test_blind_control_averages_component_minima_after_assignment(self):
        rows = []
        choices = {}
        for component in ("a", "b"):
            for wording in range(6):
                qid = f"{component}{wording}"
                row = {"query_id": qid, "component_id": component, "actions": {}}
                for depth in audit.DEPTHS:
                    ap = float(wording % 2 == (0 if depth == 20 else 1))
                    row["actions"][str(depth)] = {"ap10": ap, "explicit_negative_rate10": 0., "unjudged_rate10": 0.}
                choices[qid] = 20 if component == "a" else 50
                rows.append(row)
        blind = audit.blind_matched_component_records(rows, choices, {"a": 0, "b": 0})
        for record in blind:
            self.assertEqual(record["mean_ap10"], .5)
            self.assertEqual(record["worst_wording_ap10"], 0.)
            self.assertEqual(record["mean_depth"], 35.)

    def test_bootstrap_keeps_component_vectors_and_fixed_draw_sequence(self):
        fields = ("mean_ap10", "worst_wording_ap10", "explicit_negative_rate10", "unjudged_rate10", "mean_depth")
        records = {"adaptive_depth": [], "original50": []}
        for component, value in (("a", 0.), ("b", 1.)):
            records["adaptive_depth"].append({"component_id": component, **dict.fromkeys(fields, value)})
            records["original50"].append({"component_id": component, **dict.fromkeys(fields, 0.)})
        contrast, draw_hash = audit.independent_bootstrap(records, seed=1, replicates=4)
        draws = [[0, 0], [1, 0], [1, 1], [1, 1]]
        self.assertEqual(draw_hash, hashlib.sha256(json.dumps(draws, separators=(",", ":")).encode()).hexdigest())
        self.assertAlmostEqual(contrast["adaptive_depth_minus_original50"]["mean_ap10"]["ci95"][0], .0375)

    def test_nested_selection_preserves_all_synthetic_components(self):
        rows = []
        for component in range(36):
            for wording in range(6):
                qid = f"q{component:02d}_{wording}"
                rows.append({"query_id": qid, "component_id": f"c{component:02d}", "intent_id": f"f{component:02d}",
                             "features": [float(component + wording)] * 12,
                             "actions": {str(depth): {"ap10": .2, "explicit_negative_rate10": .1, "unjudged_rate10": .2}
                                         for depth in audit.DEPTHS}})
        predictions, selections, outer = audit.independent_nested_predictions(rows)
        self.assertEqual(len(predictions), 216)
        self.assertEqual(len({row["query_id"] for row in predictions}), 216)
        self.assertEqual(set(row["chosen_depth"] for row in predictions), {20})
        self.assertEqual(set(row["selected_alpha"] for row in predictions), {10.})
        self.assertEqual(set(row["selected_price"] for row in predictions), {0.})
        for index, selection in enumerate(selections):
            serialized = audit.serialized_selection(selection)
            self.assertEqual(serialized["outer_fold"], index)
            self.assertEqual(len(serialized["router_search"]), 20)
            self.assertEqual(len(serialized["inner_folds"]), 5)
            self.assertTrue(all(len(fold["test_components"]) == 6 for fold in serialized["inner_folds"]))
            inner_components = set(selection["inner_folds"])
            self.assertTrue(all(outer[component] != index for component in inner_components))
            self.assertEqual(len(inner_components), 30)
        choices, components, query_records, summaries = audit.policy_results(rows, predictions, outer)
        self.assertEqual(len(query_records), 216 * 8)
        self.assertEqual(summaries["adaptive_depth"]["mean_depth"], 20.)
        self.assertEqual(summaries["blind_matched_cost"]["depth_counts"], {"20": 216})

    def test_gate_requires_all_six_conditions(self):
        summaries = {"adaptive_depth": {"mean_depth": 35., "mean_ap10": .2, "worst_wording_ap10": .1, "explicit_negative_rate10": .1},
                     "original50": {"mean_ap10": .2, "worst_wording_ap10": .1, "explicit_negative_rate10": .1}}
        contrasts = {"adaptive_depth_minus_original50": {"mean_ap10": {"ci95": [-.005, .005]}},
                     "adaptive_depth_minus_blind_matched_cost": {"mean_ap10": {"ci95": [.001, .01]}}}
        self.assertTrue(all(audit.independent_gate(summaries, contrasts, [20, 50]).values()))
        contrasts["adaptive_depth_minus_blind_matched_cost"]["mean_ap10"]["ci95"][0] = 0.
        gate = audit.independent_gate(summaries, contrasts, [20, 50])
        self.assertEqual(sum(gate.values()), 5)
        self.assertFalse(gate["ap_delta_blind_control_ci_lower_positive"])


if __name__ == "__main__":
    unittest.main()
