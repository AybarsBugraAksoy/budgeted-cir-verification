"""Synthetic tests of adaptive-depth fitting, routing and split integrity."""
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from adaptive_depth_router import ACTIONS, choose_actions, component_folds, fit_ridge, global_ranking
import evaluate_adaptive_depth as evaluation


def synthetic_rows(component_count=36):
    rows = []
    for c in range(component_count):
        for wording in range(6):
            values = [float(c)] + [0.] * 11
            rows.append({"query_id": f"c{c:02d}-w{wording}", "component_id": f"c{c:02d}",
                         "intent_id": f"c{c:02d}", "reference_group": f"c{c:02d}",
                         "feature_names": list(evaluation.FEATURE_NAMES), "feature_values": values,
                         "features": dict(zip(evaluation.FEATURE_NAMES, values)),
                         "actions": {str(k): {"ranking": [f"i{i}" for i in range(k)],
                                                "ap10": .1 + (k - 20) / 150,
                                                "explicit_negative_rate10": .1, "unjudged_rate10": .5} for k in ACTIONS}})
    return rows


class AdaptiveDepthRouterTests(unittest.TestCase):
    def test_folds_are_balanced_deterministic_and_component_grouped(self):
        components = [f"component-{i}" for i in range(36)]
        first = component_folds(components * 6, 6, "mock-outer")
        self.assertEqual(first, component_folds(list(reversed(components)), 6, "mock-outer"))
        self.assertEqual([len(f) for f in first], [6] * 6)
        self.assertEqual(sorted(c for f in first for c in f), sorted(components))
        for outer in first:
            inner = component_folds([c for c in components if c not in outer], 5, "mock-inner")
            self.assertEqual([len(f) for f in inner], [6] * 5)
            self.assertTrue(all(not set(f) & set(outer) for f in inner))

    def test_fit_scaler_uses_training_rows_and_zero_variance_is_safe(self):
        model = fit_ridge([[1., 5.], [3., 5.]], [[-.1, 0., .1], [.1, .2, .3]], ["signal", "constant"], .1)
        np.testing.assert_allclose(model.center, [2., 5.])
        np.testing.assert_allclose(model.scale, [1., 1.])
        before = model.to_dict()
        predictions = model.predict_deltas([[1000., -1000.]])
        self.assertEqual(model.to_dict(), before)
        self.assertEqual(predictions.shape, (1, 4))
        self.assertEqual(predictions[0, 0], 0.)
        np.testing.assert_allclose(model.coefficients[1], [0., 0., 0.])

    def test_almost_constant_training_feature_uses_frozen_scale_cutoff(self):
        model = fit_ridge([[0.], [1e-13]], [[0., .1, .2], [0., .1, .2]], ["tiny"], 1.)
        self.assertEqual(model.scale.tolist(), [1.])

    def test_ridge_mean_loss_normalization_matches_hand_solution(self):
        x = [[-1.], [1.]]
        y = [[-1., -2., -3.], [1., 2., 3.]]
        model = fit_ridge(x, y, ["x"], .5)
        np.testing.assert_allclose(model.coefficients, [[2/3, 4/3, 2.]])
        np.testing.assert_allclose(model.intercept, [0., 0., 0.])

    def test_cost_penalty_and_ties_prefer_shallower_depth(self):
        self.assertEqual(choose_actions([[0., .01, .02, .03]], .03), [20])
        self.assertEqual(choose_actions([[0., .01, .02, .03]], 0), [50])
        self.assertEqual(choose_actions([[0., .1, .1 + 5e-13, 0.]], 0), [30])
        self.assertEqual(choose_actions([[0., -.1, -.2, -.3]], 0), [20])

    def test_global_ranking_allows_new_candidates_to_displace_first_twenty(self):
        ids = [f"c{i}" for i in range(50)]
        scores = [.2] * 20 + [.9] + [.1] * 29
        ranked = global_ranking(ids, scores, 30)
        self.assertEqual(ranked[:3], ["c20", "c0", "c1"])
        self.assertEqual(len(ranked), 30)
        self.assertEqual(len(set(ranked)), 30)
        self.assertEqual(global_ranking(ids, scores, 20), ids[:20])

    def test_prediction_interface_has_no_query_label_or_late_score_argument(self):
        model = fit_ridge([[0.], [1.]], [[0., .1, .2], [.1, .2, .3]], ["early"], 1.)
        with self.assertRaises(TypeError):
            model.predict_deltas([[.5]], positives={"secret"})
        with self.assertRaises(ValueError):
            model.predict_deltas([[.5, .7]])

    def test_invalid_numeric_inputs_fail_before_any_routing(self):
        with self.assertRaises(ValueError):
            fit_ridge([[float("nan")]], [[0., 0., 0.]], ["x"], 1.)
        with self.assertRaises(ValueError):
            fit_ridge([[1.]], [[0., 0., 0.]], ["x"], 0.)
        with self.assertRaises(ValueError):
            choose_actions([[.1, 0., 0., 0.]], 0.)
        with self.assertRaises(ValueError):
            choose_actions([[0., 0., 0., 0.]], -.1)
        with self.assertRaises(ValueError):
            global_ranking(["same"] * 20, [.5] * 20, 20)
        self.assertEqual(ACTIONS, (20, 30, 40, 50))

    def test_nested_predictions_train_only_on_other_complete_components(self):
        rows = synthetic_rows()
        folds, selections, predictions = evaluation.nested_cross_validate(rows, alphas=(1.,), prices=(0.,))
        self.assertEqual(len(predictions), 216)
        self.assertEqual(len({r["query_id"] for r in predictions}), 216)
        for fold in folds:
            train = set(fold["train_components"]); test = set(fold["test_components"])
            self.assertFalse(train & test)
            self.assertEqual((len(train), len(test)), (30, 6))
            expected = np.mean([r["feature_values"] for r in rows if r["component_id"] in train], axis=0)
            np.testing.assert_allclose(fold["fitted_model"]["center"], expected)
            for inner in selections[fold["outer_fold"]]["inner_folds"]:
                self.assertTrue(set(inner["test_components"]) <= train)
                self.assertFalse(set(inner["test_components"]) & test)

    def test_no_eligible_ridge_config_uses_prespecified_fixed50_fallback(self):
        class ZeroModel:
            def predict_deltas(self, values):
                return np.zeros((len(values), 4))
        with patch.object(evaluation, "fit_ridge", return_value=ZeroModel()):
            selected = evaluation.select_settings(synthetic_rows(6), 2, "mock", alphas=(1.,), prices=(0.,))
        self.assertEqual(selected["selected_router"], {"mode": "fallback50", "alpha": None, "price": None})
        self.assertEqual(selected["selected_static_depth"], 50)

    def test_blind_worst_is_average_of_vector_minima_and_cost_histogram_matches(self):
        rows = synthetic_rows(6)
        predictions = []
        for row in rows:
            component_index = int(row["component_id"][1:])
            wording = int(row["query_id"][-1])
            for depth in ACTIONS:
                row["actions"][str(depth)]["ap10"] = (float((depth == 20) == (wording == 0)) if wording < 2 else 1.)
            predictions.append({"query_id": row["query_id"], "component_id": row["component_id"], "outer_fold": 0,
                                "chosen_depth": 20 if component_index < 3 else 50, "inner_selected_static_depth": 50})
        records, components = evaluation.policy_records(rows, predictions)
        blind = [r for r in components if r["policy"] == "blind_matched_cost"]
        self.assertEqual([r["worst_wording_ap10"] for r in blind], [0.] * 6)
        per_wording = [r for r in records if r["policy"] == "blind_matched_cost" and r["component_id"] == "c00"]
        self.assertEqual(min(r["ap10"] for r in per_wording), .5)
        summaries = evaluation.summarize(records, components)
        for key in ("mean_depth", "p90_depth", "depth_counts", "total_logical_checks"):
            self.assertEqual(summaries["adaptive_depth"][key], summaries["blind_matched_cost"][key])

    def test_protocol_sidecar_is_checked_before_trusting_self_declared_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol = Path(directory) / "protocol.json"
            protocol.write_text("{}")
            protocol.with_suffix(".sha256").write_text("0" * 64)
            with self.assertRaisesRegex(ValueError, "digest sidecar"):
                evaluation.validate_protocol(protocol)

    def test_development_requires_all_six_wordings_and_consistent_feature_order(self):
        rows = synthetic_rows(6)
        evaluation.validate_data(rows, 36, 6)
        with self.assertRaises(ValueError):
            evaluation.validate_data(rows[:-1])
        rows[0]["feature_values"][0] = 100.
        with self.assertRaisesRegex(ValueError, "representations differ"):
            evaluation.validate_data(rows)


if __name__ == "__main__":
    unittest.main()
