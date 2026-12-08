#!/usr/bin/env python3
"""Analyze the prospectively fixed96-component supplemental AP comparison.

All96 inputs remain in every mean, including zero-positive shortlists. There
is one incoming input per component, so no worst-wording robustness is claimed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

from prepare_breadth_scoring import ROOT, by_id, read_rows, sha256
from prepare_breadth_fresh_scoring import BASE, verify_protocol_sources
import merge_breadth_scores as merger
import run_breadth_verifier as collector

sys.path.insert(0, str(ROOT / "src"))
from budgeted_cir import average_precision_at_k, paired_group_bootstrap


def ranking_metrics(ranking, pool, positives, negatives):
    if (len(ranking) != len(pool) or len(pool) < 10
            or len(set(pool)) != len(pool) or set(ranking) != set(pool)):
        raise ValueError("Ranking must retain the entire unique intended shortlist")
    if not positives or positives & negatives:
        raise ValueError("Need nonempty, noncontradictory known-positive labels")
    known = len(set(pool) & positives)
    top = ranking[:10]
    return {
        "ap10": average_precision_at_k(ranking, positives, 10),
        "explicit_negative_rate10": sum(x in negatives for x in top) / 10,
        "unjudged_rate10": sum(x not in positives and x not in negatives for x in top) / 10,
        "shortlist_hit": float(known > 0),
        "known_positive_recall": known / len(positives),
        "positive_first_ap10_ceiling": min(10, known) / min(10, len(positives)),
    }


def rank_original(candidates, scores):
    if len(candidates) != len(scores) or len(set(candidates)) != len(candidates):
        raise ValueError("Scores must align one-to-one with unique candidates")
    if any(isinstance(x, bool) or not isinstance(x, (int, float))
           or not math.isfinite(x) or not 0 <= x <= 1 for x in scores):
        raise ValueError("Need finite actual binary scores in[0,1]")
    return [candidates[i] for i in sorted(range(len(candidates)), key=lambda i: (-scores[i], i))]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=BASE)
    args = parser.parse_args()
    out = args.directory.resolve()
    parent_path = out / "protocol.json"
    scoring_path = out / "scoring_protocol.json"
    plan_path = out / "shards/shards.json"
    selection_path = out / "selection/manifest.jsonl"
    selection_summary_path = out / "selection/selection.json"
    expanded_path = out / "lincir/retrieval_manifest.jsonl"
    scores_path = out / "model_scores.jsonl"
    parent = verify_protocol_sources(parent_path, [Path(__file__), selection_path, selection_summary_path,
                                                  ROOT / "src/budgeted_cir.py"])
    plan = json.loads(plan_path.read_text())
    required = [parent_path, plan_path, expanded_path, Path(__file__), Path(merger.__file__),
                Path(collector.__file__), Path(collector.frozen.__file__)]
    required.extend(Path(s["inputs"]) for s in plan["shards"])
    verify_protocol_sources(scoring_path, required)
    if (parent.get("expected_inputs") != 96 or parent.get("bootstrap_replicates") != 2000
            or parent.get("seed") != 586):
        raise ValueError("Fresh analysis protocol must fix96inputs/2000replicates/seed586")
    # Re-running the strict merger validates all physical journals, full logits,
    # input identities, batches, configurations and source contracts; exact
    # existing outputs are accepted without changing their bytes.
    provenance = merger.merge(plan_path, scoring_path, sha256(scoring_path), scores_path)
    if (provenance["input_count"] != 96 or provenance["reference_component_count"] != 96
            or provenance["actual_judgment_count"] != 4800
            or provenance["split"] != "fresh_external"
            or provenance["baseline_top20_scores_reused"] is not False):
        raise ValueError("Require complete new96x50 physical judgments from the fresh cohort")
    selected = by_id(read_rows(selection_path))
    expanded = by_id(read_rows(expanded_path))
    cached = by_id(read_rows(scores_path))
    if len(selected) != 96 or set(selected) != set(expanded) or set(selected) != set(cached):
        raise ValueError("All prospective query IDs must be present without omissions")
    selection_summary = json.loads(selection_summary_path.read_text())
    if sha256(selection_path) != selection_summary["manifest"]["sha256"]:
        raise ValueError("Prospective query selection changed")
    policies = ("retrieval20", "original20", "original50")
    metrics = {p: {} for p in policies}
    query_rows, diagnostics, rankings = [], [], []
    components = set()
    for qid in sorted(selected):
        source, retrieved, row = selected[qid], expanded[qid], cached[qid]
        component = source["component_id"]
        if component in components or component in selection_summary["old_observed_study_components"]:
            raise ValueError("Repeated or old-study reference component in supplemental cohort")
        components.add(component)
        candidates = retrieved["candidate_ids"]
        if (len(candidates) != 50 or row["candidate_ids"] != candidates
                or row["candidate_ranks"] != list(range(1, 51))
                or row["component_id"] != component or row["reference_group"] != component
                or row["intent_id"] != source["intent_id"]):
            raise ValueError("Fresh model outputs changed candidates or query/component identity")
        positive, negative = set(source["positive_candidates"]), set(source["negative_candidates"])
        if set(row["positives"]) != positive or set(row["negatives"]) != negative:
            raise ValueError("Fresh model outputs changed fixed public label sets")
        scores = row["scores"]
        order = {
            "retrieval20": candidates[:20],
            "original20": rank_original(candidates[:20], scores[:20]),
            "original50": rank_original(candidates, scores),
        }
        for policy, ranking in order.items():
            pool = candidates if policy == "original50" else candidates[:20]
            result = ranking_metrics(ranking, pool, positive, negative)
            metrics[policy][qid] = {"reference_group": component, "mean_ap10": result["ap10"]}
            query_rows.append({"query_id": qid, "component_id": component, "policy": policy, **result})
        delta = metrics["original50"][qid]["mean_ap10"] - metrics["original20"][qid]["mean_ap10"]
        entering = [x for x in order["original50"][:10] if x not in candidates[:20]]
        diagnostics.append({
            "query_id": qid, "component_id": component,
            "known_positives_top20": len(set(candidates[:20]) & positive),
            "known_positives_top50": len(set(candidates) & positive),
            "new_candidates_in_top10": len(entering),
            "new_known_positives_in_top10": sum(x in positive for x in entering),
            "new_explicit_negatives_in_top10": sum(x in negative for x in entering),
            "new_unjudged_in_top10": sum(x not in positive and x not in negative for x in entering),
            "ap10_difference_original50_minus_original20": delta,
        })
        rankings.append({"query_id": qid, "component_id": component,
                         "candidate_ids": candidates, "original_scores": scores, "rankings": order})
    contrast = paired_group_bootstrap(metrics["original50"], metrics["original20"], "mean_ap10", 2000, 586)
    contrast["inputs"] = contrast.pop("intents")
    checks = {"mean_point_gain_at_least_one_pp": contrast["difference"] >= .01,
              "mean_nominal_ci_lower_strictly_positive": contrast["ci95"][0] > 0}
    # The primary criterion is fixed, not derived from whichever output looks best.
    rule = parent.get("primary_criterion", {})
    if (rule.get("mean_ap10_difference_at_least") != .01
            or rule.get("mean_ap10_ci95_lower_strictly_above") != 0.0):
        raise ValueError("Fresh primary criterion differs from the prespecified+1pp/positive-lower-bound rule")
    summaries = {}
    metric_names = [k for k in query_rows[0] if k not in {"query_id", "component_id", "policy"}]
    for policy in policies:
        values = [r for r in query_rows if r["policy"] == policy]
        if len(values) != 96:
            raise ValueError("Policy denominator changed")
        summaries[policy] = {key: sum(r[key] for r in values) / 96 for key in metric_names}
        summaries[policy]["mean_ap10"] = summaries[policy].pop("ap10")
    counts = {
        "inputs_helped": sum(d["ap10_difference_original50_minus_original20"] > 0 for d in diagnostics),
        "inputs_harmed": sum(d["ap10_difference_original50_minus_original20"] < 0 for d in diagnostics),
        "inputs_unchanged": sum(d["ap10_difference_original50_minus_original20"] == 0 for d in diagnostics),
        "zero_positive_top20": sum(d["known_positives_top20"] == 0 for d in diagnostics),
        "zero_positive_top50": sum(d["known_positives_top50"] == 0 for d in diagnostics),
        "zero_positive_top20_recovered_in_top50": sum(d["known_positives_top20"] == 0 and d["known_positives_top50"] > 0 for d in diagnostics),
    }
    summary = {
        "study": "PROSPECTIVELY_FIXED_SUPPLEMENTAL_AP_VALIDATION",
        "inputs": 96, "reference_components": 96, "one_input_per_component": True,
        "same_gallery_as_development": True, "external_dataset_validation": False,
        "old_heldout_inputs_used": False, "worst_wording_robustness_evaluated": False,
        "physical_judgments": 4800, "rewrites_used": False,
        "logical_judgments_per_input": {"retrieval20": 0, "original20": 20, "original50": 50},
        "parent_protocol_sha256": sha256(parent_path), "scoring_protocol_sha256": sha256(scoring_path),
        "selection_manifest_sha256": sha256(selection_path), "scores_sha256": sha256(scores_path),
        "analysis_script_sha256": sha256(Path(__file__)),
        "summaries": summaries, "original50_minus_original20": {"mean_ap10": contrast},
        "primary_criterion_checks": checks, "primary_criterion_met": all(checks.values()),
        "diagnostic_counts": counts,
        "new_candidate_promotions": {k: sum(d[k] for d in diagnostics) for k in [
            "new_candidates_in_top10", "new_known_positives_in_top10",
            "new_explicit_negatives_in_top10", "new_unjudged_in_top10"]},
        "gpu_forward_seconds": provenance["gpu_forward_seconds"],
        "preprocessing_seconds": provenance["preprocessing_seconds"],
        "max_worker_wall_seconds": provenance["max_worker_wall_seconds"],
        "peak_memory_allocated_bytes": provenance["peak_memory_allocated_bytes"],
        "scope": "Supplemental AP comparison on96 metadata-screened public PinPoint inputs from reference components disjoint from the old165-family study. One incoming wording/component; no native-six robustness or crossdataset claim. Public metadata/released-baseline auditing was global; new-method query outcomes were reserved. Nominal paired component-bootstrap intervals condition on cohort, public labels and realized cache, omitting annotation and numerical-run uncertainty. No authoritative relabeling or independent human certification.",
    }
    write_csv(out / "policy_metrics.csv", [{"policy": p, **summaries[p]} for p in policies])
    write_csv(out / "per_query_policy_metrics.csv", query_rows)
    write_csv(out / "candidate_breadth_diagnostics.csv", diagnostics)
    (out / "rankings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rankings))
    (out / "analysis_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    decision = {"parent_protocol_sha256": sha256(parent_path), "scoring_protocol_sha256": sha256(scoring_path),
                "checks": checks, "primary_criterion_met": all(checks.values()),
                "role": "Prospective supplemental AP result; no wording robustness or externaldataset conclusion"}
    (out / "primary_decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
