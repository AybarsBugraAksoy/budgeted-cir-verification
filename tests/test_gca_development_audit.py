"""Failure-focused, model-free checks of the independent full-DEV auditor."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "scripts/audit_gca_development.py"
spec = importlib.util.spec_from_file_location("independent_full_gca", path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def plan():
    return audit.independent_plan("query", [f"i{i}" for i in range(44)], [.9 - i / 100 for i in range(20)])


def probabilities(group, order, winners):
    result = dict.fromkeys(audit.LABELS, 0.)
    for label, cid in zip(audit.LABELS[:-1], group["orders"][order]):
        if cid in winners:
            result[label] = 1 / len(winners)
    if audit.ABSTAIN in winners:
        result["U"] = 1 / len(winners)
    return result


class IndependentDevelopmentAudit(unittest.TestCase):
    def test_unicode_collector_and_controller_serializations_remain_distinct(self):
        value = {"instruction": "Make a red chair — keep the pattern.", "query_id": "unicode"}
        self.assertEqual(audit.collector_fingerprint(value), "ad0a9bdc183ae1d1f20c59f0da7442be97e00d2e7d30bbbfa7f4a4e844a4d0b3")
        self.assertEqual(audit.controller_fingerprint(value), "f0742c9d95a6ff44412cfee72ab5acb48dc6e10dc36500957045697150e9e3cb")

    def test_exact_group_swaps_preserve_every_unaffected_anchor(self):
        p = plan()
        obs = {}
        for group in p["groups"]:
            winner = group["challenger_ids"][0]
            obs[group["group_id"]] = {order: (probabilities(group, order, {winner}), True) for order in audit.ORDERS}
        ranking, decisions = audit.comparative_ranking(p, obs, "gca")
        self.assertEqual(len([row for row in decisions if row["winner"]]), 3)
        self.assertEqual([ranking[i - 1] for i in (1, 5, 10)], ["i20", "i28", "i36"])
        self.assertTrue(all(ranking[i] == p["baseline_ranking"][i] for i in range(20) if i not in (0, 4, 9)))
        self.assertEqual(set(ranking), set(p["candidate_ids"]))
        with self.assertRaises(audit.AuditError):
            audit.independent_plan("q", ["same"] * 44, [.5] * 20)

    def test_forward_only_never_reads_or_duplicates_reverse(self):
        group = plan()["groups"][0]
        winner = group["challenger_ids"][0]
        class ForwardOnly(dict):
            def __getitem__(self, key):
                if key != "forward":
                    raise AssertionError("One-order control read another observation")
                return super().__getitem__(key)
        observed = ForwardOnly(forward=(probabilities(group, "forward", {winner}), True))
        self.assertEqual(audit.group_choice(group, observed, "forward_only")[0], winner)

    def test_different_argmax_tie_sets_are_not_order_agreement(self):
        group = plan()["groups"][0]
        left = set(group["challenger_ids"][:2]); right = set(group["challenger_ids"][2:4])
        observed = {"forward": (probabilities(group, "forward", left), True),
                    "reverse": (probabilities(group, "reverse", right), True)}
        winner, reason, _ = audit.group_choice(group, observed, "agreement_required")
        self.assertIsNone(winner)
        self.assertEqual(reason, "order_disagreement")
        with self.assertRaises(audit.AuditError):
            audit.group_choice(group, {"forward": observed["forward"]}, "gca")

    def test_valid_format_failure_retains_but_is_not_missing_evidence(self):
        group = plan()["groups"][0]; winner = group["challenger_ids"][0]
        observed = {order: (probabilities(group, order, {winner}), order == "reverse") for order in audit.ORDERS}
        self.assertEqual(audit.group_choice(group, observed, "gca")[:2], (None, "answer_format_guard"))

    def test_fixed_borda_ties_return_initial_retrieval_order(self):
        ids = [f"i{i}" for i in range(50)]; scores = [i / 49 for i in range(50)]
        p = audit.independent_plan("q", ids[:44], scores[:20])
        rankings = audit.pointwise_rankings(p, ids, scores)
        self.assertEqual(rankings["original44"], ids[:44][::-1])
        self.assertEqual(rankings["rank_fusion"], ids[:44])

    def test_bootstrap_preserves_complete_components_and_linear_quantiles(self):
        rows = []
        for component in range(2):
            for wording in range(6):
                for policy in audit.POLICIES:
                    rows.append({"query_id": f"q{component}_{wording}", "component_id": f"c{component}",
                                 "policy": policy, "ap10": float(component) if policy == "gca" else 0.,
                                 "explicit_negative_rate10": 0., "unjudged_rate10": 0.})
        selected = {row["query_id"] for row in rows}
        _, contrasts, units, draw_hash = audit.cohort_summary(rows, selected, seed=1, replicates=4)
        self.assertEqual(units, ["c0", "c1"])
        draws = [[0, 0], [1, 0], [1, 1], [1, 1]]
        self.assertEqual(draw_hash, hashlib.sha256(json.dumps(draws, separators=(",", ":")).encode()).hexdigest())
        self.assertAlmostEqual(contrasts["gca_minus_original20"]["mean_ap10"]["ci95"][0], .0375)
        self.assertEqual(contrasts["gca_minus_original20"]["mean_ap10"]["ci95"][1], 1.)
        incomplete = [row for row in rows if row["query_id"] != "q0_0"]
        with self.assertRaises(audit.AuditError):
            audit.cohort_summary(incomplete, selected, seed=1, replicates=4)

    def test_advancement_rejects_a_strict_gain_smaller_than_fixed_tolerance(self):
        values = {policy: {"mean_ap10": .1, "worst_wording_ap10": .05, "explicit_negative_rate10": .1} for policy in audit.POLICIES}
        values["gca"]["mean_ap10"] = .2
        values["rank_fusion"]["mean_ap10"] = .2 - 1e-13
        summaries = {"all216": values, "exclude_pilot204": copy.deepcopy(values)}
        contrasts = {"all216": {"gca_minus_original50": {"mean_ap10": {"estimate": .1, "ci95": [.01, .2]}}}}
        conditions = audit.progression_conditions(summaries, contrasts)
        self.assertFalse(conditions["mean_above_rank_fusion"])
        self.assertFalse(all(conditions.values()))

    def test_origin_tampering_is_rejected_even_with_valid_model_scores(self):
        record = {"query_id": "q", "group_id": "g0", "order": "forward", "instruction": "café"}
        source = {"origin": "pilot", "cache_path": "/real/source.jsonl", "run_fingerprint": "actual-run"}
        origin = {**{field: record[field] for field in ("query_id", "group_id", "order")}, "origin": "pilot",
                  "source_cache": source["cache_path"], "source_cache_sha256": "actual-sha",
                  "source_key": ["q", "g0", "forward"], "source_run_fingerprint": "actual-run",
                  "record_sha256": audit.collector_fingerprint(record),
                  "record_hash_serialization": "UTF-8 JSON, sorted keys, compact separators, ensure_ascii=False, allow_nan=False"}
        audit.verify_origin(origin, record, source, "actual-sha")
        origin["origin"] = "new"
        with self.assertRaises(audit.AuditError):
            audit.verify_origin(origin, record, source, "actual-sha")

    def test_small_source_dimension_uses_the_actual_resize_policy(self):
        self.assertEqual(audit.smart_grid(14, 1000), [1, 272, 4])
        with self.assertRaises(audit.AuditError):
            audit.smart_grid(1, 201)

    def test_nonfinite_or_duplicate_json_cannot_enter_an_audit(self):
        for text in ['{"A":1,"A":2}', '{"A":NaN}']:
            with self.assertRaises(audit.AuditError):
                audit.decode(text)


if __name__ == "__main__":
    unittest.main()
