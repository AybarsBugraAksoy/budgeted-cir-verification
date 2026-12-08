#!/usr/bin/env python3
"""Analyze a COMPLETE 774-input full-gallery HELD-OUT score experiment.

Evaluates frozen held-out decision rules conditional on released labels,
AI-reviewed rewrites and the realized cache. This is a controlled experiment,
not a claim about fully automatic deployment or human-certified relevance.
Incomplete, synthetic, incompatible or unmatched model caches are rejected.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from budgeted_cir import (POLICIES, CachedQuery, aggregate_intents, evaluate_ranking,
                         paired_group_bootstrap, rerank, summarize,
                         third_check_diagnostic, validate_cache)
from analyze_model_pilot import (EPS, EXPECTED_CALLS, SELECTORS, arithmetic_check,
                                 audit_runtime, csv_rows, dump, jsonl, query_seed,
                                 same, sha256)

CONTROLS = ("random", "entropy", "head_margin")
ANALYSIS_DEPENDENCIES = (
    "src/budgeted_cir.py", "scripts/analyze_model_pilot.py",
    "scripts/curate_heldout_rewrites.py", "scripts/heldout_contracts.py",
    "scripts/prepare_heldout_shards.py", "scripts/merge_heldout_scores.py",
    "scripts/prepare_development_shards.py", "scripts/curate_development_rewrites.py",
    "scripts/merge_development_scores.py", "scripts/summarize_verifier_run.py",
)
PLAN_RULES = {
    "expected_inputs": 774, "expected_intents": 129,
    "expected_reference_components": 123, "shard_count": 8,
    "physical_judgments": 46440, "gallery_images": 109598,
    "seed": 586, "bootstrap_replicates": 2000, "random_seeds": 10,
    "primary_hypothesis": {"controls": list(CONTROLS), "metric": "worst_wording_ap10",
        "all_lower_bounds_strictly_positive": True,
        "mean_noninferiority_control": "entropy", "mean_noninferiority_margin": -.01},
    "overall_decision": "All three worst-wording lower bounds >0 AND mean D-minus-entropy lower bound >-0.01",
    "bootstrap_unit": "Whole reference components; retain every family/wording and equal intent weighting with a varying resampled denominator",
    "component_family_sizes": {"1": 122, "7": 1},
    "secondary_cost_controls": ["original", "two_view"],
    "secondary_decision_role": "None; separate descriptive intervals with no simultaneous coverage or primary-success claim",
    "finite_seed_scope": "Random-selector family minima/ranges computed per seed before averaging; reference bootstrap does not separately capture finite-seed Monte Carlo uncertainty",
    "semantic_scope": "Public labels and AI source-only review; no independent human semantic certification",
}


def write_analysis_plan(path, protocol_path):
    frozen = {relative:sha256(ROOT / relative) for relative in ANALYSIS_DEPENDENCIES}
    frozen["scripts/analyze_heldout_full.py"] = sha256(Path(__file__))
    plan = {**PLAN_RULES, "analysis_script_sha256": sha256(Path(__file__)),
            "policy_implementation_sha256": sha256(ROOT / "src/budgeted_cir.py"),
            "runtime_audit_helper_sha256": sha256(ROOT / "scripts/analyze_model_pilot.py"),
            "dependency_hashes": {relative:sha256(ROOT / relative) for relative in ANALYSIS_DEPENDENCIES},
            "protocol_sha256": sha256(protocol_path),
            "protocol_path": str(protocol_path.resolve()),
            "protocol": {"path":str(protocol_path.resolve()), "sha256":sha256(protocol_path)},
            "frozen_files": frozen}
    if path.exists():
        old = json.loads(path.read_text())
        if {k:v for k,v in old.items() if k != "created_utc"} != plan:
            raise ValueError("Refusing to replace a different frozen analysis plan")
        return old
    plan["created_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    dump(path, plan)
    return plan


def validate_protocol(protocol, path, analysis_plan_path):
    for key in ("expected_inputs", "expected_intents", "expected_reference_components",
                "shard_count", "seed", "bootstrap_replicates", "random_seeds"):
        if protocol.get(key) != PLAN_RULES[key]:
            raise ValueError(f"Frozen protocol differs from the prespecified analysis: {key}")
    primary = protocol.get("primary_hypothesis", {})
    for key, value in PLAN_RULES["primary_hypothesis"].items():
        if primary.get(key) != value:
            raise ValueError("Frozen primary controls, metric or noninferiority rule differs")
    if primary.get("method") != "disagreement" or primary.get("mean_noninferiority_metric") != "mean_ap10":
        raise ValueError("Unexpected frozen method or noninferiority metric")
    if protocol.get("primary_policies") != list(POLICIES):
        raise ValueError("Frozen policy set or order differs")
    if protocol.get("reference_components_size_distribution") != {"6": 122, "42": 1}:
        raise ValueError("Frozen unequal reference-component structure differs")
    frozen = protocol["frozen_files"]
    for relative, expected in frozen.items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"A protocol-frozen file changed: {relative}")
    for record in (protocol["development_merge_provenance"], protocol["review_rubric"]):
        source = Path(record["path"])
        if not source.is_absolute():
            source = ROOT / source
        if sha256(source) != record["sha256"]:
            raise ValueError("The frozen development baseline or review rubric changed")
    plan = json.loads(analysis_plan_path.read_text())
    for key, value in PLAN_RULES.items():
        if plan.get(key) != value:
            raise ValueError("The outcome-independent executable analysis plan changed")
    for key, expected in {
        "protocol_sha256": sha256(path), "analysis_script_sha256": sha256(Path(__file__)),
        "policy_implementation_sha256": sha256(ROOT / "src/budgeted_cir.py"),
        "runtime_audit_helper_sha256": sha256(ROOT / "scripts/analyze_model_pilot.py"),
    }.items():
        if plan.get(key) != expected:
            raise ValueError("Executable analysis or its protocol/dependency binding changed")
    if plan.get("dependency_hashes") != {r:sha256(ROOT / r) for r in ANALYSIS_DEPENDENCIES}:
        raise ValueError("An executable analysis dependency changed after freezing")
    expected_frozen = {r:sha256(ROOT / r) for r in ANALYSIS_DEPENDENCIES}
    expected_frozen["scripts/analyze_heldout_full.py"] = sha256(Path(__file__))
    if (plan.get("frozen_files") != expected_frozen or
            plan.get("protocol") != {"path":str(path.resolve()),"sha256":sha256(path)}):
        raise ValueError("Analysis-plan closure bindings differ from the frozen source/protocol")
    return {"path": str(path.resolve()), "sha256": sha256(path)}


def require_all_reviews_closed(plan):
    """This gate runs before opening any score cache or policy-result file."""
    if (plan.get("input_count") != 774 or plan.get("shard_count") != 8 or
            plan.get("split") != "heldout" or len(plan.get("shards", [])) != 8):
        raise ValueError("Expected the complete frozen held-out shard plan")
    seen, records = set(), []
    for shard in plan["shards"]:
        n = shard["input_count"]
        generated, reviewed, review_path = (Path(shard[k]) for k in
                                            ("generated_rewrites", "reviewed_rewrites", "rewrite_review"))
        summary_path = generated.with_suffix(generated.suffix + ".summary.json")
        for source in (generated, reviewed, review_path, summary_path):
            if not source.is_file():
                raise ValueError("Outcome access refused: not every source-only review is closed")
        summary, review = json.loads(summary_path.read_text()), json.loads(review_path.read_text())
        if (summary.get("mode") != "generate_rewrites" or summary.get("complete_inputs") != n or
                summary.get("rewrite_count") != 2*n or review.get("passed_for_diagnostic_scoring") is not True or
                review.get("inputs_reviewed") != n or review.get("rewrites_reviewed") != 2*n or
                review.get("source_generation_sha256") != sha256(generated) or
                review.get("source_sha256") != sha256(reviewed)):
            raise ValueError("Outcome access refused: incomplete or unbound generation/review")
        ids = set(shard["query_ids"])
        if len(ids) != n or seen & ids:
            raise ValueError("Held-out review plan duplicates or omits intended inputs")
        seen.update(ids)
        records.append({"shard_id": shard["shard_id"], "input_count": n,
                        "review_path": str(review_path), "review_sha256": sha256(review_path),
                        "reviewed_rewrites_sha256": sha256(reviewed)})
    if len(seen) != 774 or sorted(r["input_count"] for r in records) != [96]*7 + [102]:
        raise ValueError("Whole-reference shard coverage is not the frozen 774-input panel")
    return {"all_eight_reviews_closed_before_analysis_outcome_access": True,
            "checked_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "shards": records}


def frozen_decision(contrasts):
    primary = {c: contrasts[f"disagreement_minus_{c}:worst_wording_ap10"]["ci95"][0] > 0
               for c in CONTROLS}
    ni = contrasts["disagreement_minus_entropy:mean_ap10"]["ci95"][0] > -.01
    return {"worst_wording_control_lower_bound_passes": primary,
            "joint_all_three_worst_wording_criterion_met": all(primary.values()),
            "mean_entropy_noninferiority_margin": -.01,
            "mean_entropy_noninferiority_lower_bound_passes": ni,
            "overall_frozen_criterion_met": all(primary.values()) and ni,
            "multiplicity_rule": "Declare the primary robustness criterion met only when all three prespecified lower bounds are strictly positive. Individual two-sided 95% percentile intervals are not simultaneous confidence intervals. Secondary comparisons do not enter this conjunction."}


def shard_paths(sources):
    p = {key: Path(value["path"]) for key, value in sources.items()}
    for key, value in sources.items():
        if sha256(p[key]) != value["sha256"]:
            raise ValueError(f"A merged shard source changed: {key}")
    score, generated = p["model_scores"], p["generated_rewrites"]
    return {"scores": score, "rewrites": generated, "scored_rewrites": p["reviewed_rewrites"],
            "review": p["rewrite_review"], "retrieval": p["inputs"],
            "score_provenance": score.with_suffix(score.suffix + ".provenance.json"),
            "score_summary": score.with_suffix(score.suffix + ".summary.json"),
            "score_journal": score.with_suffix(score.suffix + ".judgments.jsonl"),
            "score_batches": score.with_suffix(score.suffix + ".batches.jsonl"),
            "rewrite_provenance": generated.with_suffix(generated.suffix + ".provenance.json"),
            "rewrite_summary": generated.with_suffix(generated.suffix + ".summary.json"),
            "rewrite_journal": generated.with_suffix(generated.suffix + ".judgments.jsonl")}


def audit_merged(cache_path, provenance, queries, retrieval_run, plan, protocol_record):
    if (provenance.get("input_count") != 774 or provenance.get("intent_count") != 129 or
            provenance.get("reference_groups") != 123 or provenance.get("shard_count") != 8 or
            provenance.get("actual_judgment_count") != 46440 or
            provenance.get("heldout_inputs_used") is not True or
            provenance.get("development_inputs_used") is not False or provenance.get("split") != "heldout" or
            provenance.get("full_release_index_scope") is not True or
            provenance.get("merged_cache_sha256") != sha256(cache_path)):
        raise ValueError("Merged provenance does not establish the complete actual held-out experiment")
    if (retrieval_run.get("n_gallery_images") != 109598 or
            retrieval_run.get("full_release_index_scope") is not True or
            retrieval_run.get("restricted_gallery") is not False or
            retrieval_run.get("heldout_inputs_used") is not True):
        raise ValueError("Expected the complete available full-release gallery, not a restricted gallery")
    intended = set(provenance["query_ids"])
    if len(intended) != 774 or intended != {q.query_id for q in queries}:
        raise ValueError("Merged cache has missing, extra or duplicate intended queries")
    plan_path = Path(provenance["shard_plan"])
    if sha256(plan_path) != provenance["shard_plan_sha256"]:
        raise ValueError("Shard plan changed after the validated merge")
    bound_protocol = provenance.get("protocol", {})
    if bound_protocol.get("sha256") != protocol_record["sha256"]:
        raise ValueError("Merged scores are bound to another protocol")
    if set(plan["query_ids"]) != intended:
        raise ValueError("Frozen plan and merged held-out IDs differ")
    source = provenance["source_retrieval"]
    for path_key, hash_key in (("retrieval_manifest", "retrieval_manifest_sha256"),
                               ("expected_queries", "expected_queries_sha256"),
                               ("strict_manifest", "strict_manifest_sha256"),
                               ("retrieval_provenance", "retrieval_provenance_sha256")):
        if sha256(Path(source[path_key])) != source[hash_key]:
            raise ValueError("The frozen full-gallery held-out inputs changed after merging")
    runtimes, shard_query_ids, label_masses = [], set(), []
    planned_shards = {r["shard_id"]: r for r in plan["shards"]}
    merged_by_id = {q.query_id: q for q in queries}
    reference_owner = {}
    if len(provenance["shards"]) != 8:
        raise ValueError("The merger must bind all eight completed shards")
    for shard in provenance["shards"]:
        paths = shard_paths(shard["sources"])
        rows = jsonl(paths["scores"])
        qs = [CachedQuery.from_mapping(r) for r in rows]
        validate_cache(qs)
        planned = planned_shards[shard["shard_id"]]
        ids = {q.query_id for q in qs}
        if (len(qs) != planned["input_count"] or ids != set(planned["query_ids"]) or
                shard_query_ids & ids):
            raise ValueError("Expected eight disjoint complete whole-reference shards")
        for q in qs:
            if q != merged_by_id[q.query_id]:
                raise ValueError("A merged score differs from its actual shard cache")
            if q.reference_group in reference_owner and reference_owner[q.reference_group] != shard["shard_id"]:
                raise ValueError("A linked reference component crosses workers")
            reference_owner[q.reference_group] = shard["shard_id"]
        shard_query_ids.update(q.query_id for q in qs)
        runtime = audit_runtime(paths, rows, qs)
        runtime["shard_id"] = shard["shard_id"]
        runtimes.append(runtime)
        for row in jsonl(paths["score_journal"]):
            result = row["result"]
            label_masses.append(min(1., math.exp(result["true_logprob"]) + math.exp(result["false_logprob"])))
    if (shard_query_ids != intended or len(reference_owner) != 123 or
            sum(r["physical_verifier_judgments"] for r in runtimes) != 46440):
        raise ValueError("Actual score shards do not cover the full intended panel")
    forward = sum(r["summed_gpu_forward_seconds"] for r in runtimes)
    preprocessing = sum(r["summed_preprocessing_seconds"] for r in runtimes)
    worker_walls = [r["scoring_wall_seconds_including_model_load"] for r in runtimes]
    return {"workers": 8, "physical_verifier_judgments": 46440,
        "shard_input_counts": [planned_shards[i]["input_count"] for i in sorted(planned_shards)],
        "gpu_name": provenance["common_runtime_profile"]["gpu_name"],
        "summed_gpu_forward_seconds": forward, "summed_preprocessing_seconds": preprocessing,
        "sum_recorded_worker_wall_seconds": sum(worker_walls),
        "maximum_recorded_worker_wall_seconds": max(worker_walls),
        "workers_resumed_before_final_summary": sum(r["latest_scoring_run_new_judgments"] != r["physical_verifier_judgments"] for r in runtimes),
        "judgments_per_summed_gpu_forward_second": 46440 / forward,
        "max_peak_allocated_bytes": max(r["peak_memory_allocated_bytes"] for r in runtimes),
        "max_peak_reserved_bytes": max(r["peak_memory_reserved_bytes"] for r in runtimes),
        "rewrite_generation_attempts": sum(r["n_generation_attempts"] for r in runtimes),
        "rewrite_generation_retry_inputs": sum(r["n_retry_inputs"] for r in runtimes),
        "rewrite_generated_tokens_including_attempts": sum(r["rewrite_generated_tokens"] for r in runtimes),
        "rewrite_generation_gpu_seconds": sum(r["rewrite_generation_gpu_seconds"] for r in runtimes),
        "reviewed_rewrite_strings_edited": sum(r["rewrite_panel"]["reviewed_rewrite_strings_edited"] for r in runtimes),
        "inputs_with_post_edits": sum(r["rewrite_panel"]["inputs_with_post_edits"] for r in runtimes),
        "label_mass": {"min": min(label_masses), "median": statistics.median(label_masses),
                       "mean": statistics.mean(label_masses), "max": max(label_masses),
                       "count_below_0_1": sum(x < .1 for x in label_masses),
                       "count_below_0_5": sum(x < .5 for x in label_masses)},
        "worker_runtimes": runtimes,
        "interpretation": "Forward seconds sum synchronized model-forward wall time across GPU workers. Maximum recorded worker wall is a parallel-runtime proxy, not a measured overall job makespan. Wall summaries describe final processes when resumes occurred. Replay budgets exclude generation and untimed AI review; per-policy deployment latency was not measured."}


def make_figure(out, policy_rows, contrasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["policy"] for r in policy_rows]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.2, 1]})
    x = range(len(names))
    axes[0].plot(x, [100*r["mean_ap10"] for r in policy_rows], "o-", label="Mean AP@10")
    axes[0].plot(x, [100*r["worst_wording_ap10"] for r in policy_rows], "s-", label="Worst-wording AP@10")
    axes[0].set_xticks(list(x), names, rotation=45, ha="right")
    axes[0].set_ylabel("AP@10 (%)")
    axes[0].legend(frameon=False)
    controls = ["random", "entropy", "head_margin"]
    for i, control in enumerate(controls):
        c = contrasts[f"disagreement_minus_{control}:worst_wording_ap10"]
        lo, hi = [100*v for v in c["ci95"]]
        point = 100*c["difference"]
        axes[1].hlines(i, lo, hi, linewidth=1.5)
        axes[1].plot(point, i, "o")
    axes[1].axvline(0., color="0.5", linewidth=.8)
    axes[1].set_yticks(range(3), ["D − random", "D − entropy", "D − head-margin"])
    axes[1].set_xlabel("Worst-wording AP@10 difference (percentage points)")
    axes[1].set_title("Paired 95% reference-cluster bootstrap intervals")
    fig.suptitle("Frozen HELD-OUT controlled evaluation | 129 families, 123 reference components, 774 inputs\n109,598 images; AI-reviewed paraphrases and public relevance labels", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "heldout_results.png", dpi=180, bbox_inches="tight")
    fig.savefig(out / "heldout_results.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/heldout_full")
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--merge-provenance", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--plan", type=Path, help="Outcome-free frozen shard plan")
    parser.add_argument("--analysis-plan", type=Path)
    parser.add_argument("--review-closure", type=Path)
    parser.add_argument("--freeze-analysis", action="store_true", help="Write the outcome-independent executable analysis plan without opening any score files")
    parser.add_argument("--report", type=Path, default=ROOT / "research/heldout_full_results.md")
    args = parser.parse_args()
    out = args.directory.resolve()
    protocol_path = args.protocol or out / "protocol.json"
    analysis_plan_path = args.analysis_plan or out / "analysis_plan.json"
    if args.freeze_analysis:
        plan = write_analysis_plan(analysis_plan_path, protocol_path)
        print(json.dumps({"status":"analysis_frozen_without_outcome_access",
                          "path":str(analysis_plan_path), "sha256":sha256(analysis_plan_path),
                          "analysis_source_sha256":plan["analysis_script_sha256"]},indent=2))
        return
    shard_plan_path = args.plan or out / "shards/shards.json"
    for path in (protocol_path, analysis_plan_path, shard_plan_path):
        if not path.is_file():
            parser.error(f"Frozen source metadata required before outcome access: {path}")
    protocol = json.loads(protocol_path.read_text())
    protocol_record = validate_protocol(protocol, protocol_path, analysis_plan_path)
    plan = json.loads(shard_plan_path.read_text())
    review_gate = require_all_reviews_closed(plan)
    from curate_heldout_rewrites import verify_closed
    closure_path = args.review_closure or out / "review_closure.json"
    global_closure = verify_closed(protocol_path, shard_plan_path, closure_path)
    score = args.scores or out / "model_scores.jsonl"
    comparison = args.comparison or out / "policy_comparison.json"
    provenance_path = args.merge_provenance or score.with_suffix(score.suffix + ".provenance.json")
    retrieval_path = out / "lincir/retrieval_run.json"
    for path in (score, comparison, provenance_path, retrieval_path):
        if not path.is_file():
            parser.error(f"Completed actual model data required; no results were written. Missing: {path}")
    # All eight text-only review ledgers are closed above. Outcome files are
    # opened for the first time only after this gate has passed.
    replay = json.loads(comparison.read_text())
    if (replay.get("evidence_type") != "cached_model_scores" or replay.get("query_count") != 774 or
            replay.get("cache_sha256") != sha256(score) or set(replay["policies"]) != set(POLICIES) or
            replay.get("seed") != 586 or replay.get("rechecks") != 10):
        raise ValueError("Need all ten real-cache policy results for the exact 774-input cache")
    queries = [CachedQuery.from_mapping(r) for r in jsonl(score)]
    validate_cache(queries)
    if len(queries) != 774 or len({q.intent_id for q in queries}) != 129 or len({q.reference_group for q in queries}) != 123:
        raise ValueError("Expected all 123 reference groups and all six wording inputs per family")
    component_families = defaultdict(set)
    for q in queries:
        component_families[q.reference_group].add(q.intent_id)
    component_histogram = dict(Counter(str(len(v)) for v in component_families.values()))
    if component_histogram != PLAN_RULES["component_family_sizes"]:
        raise ValueError("The complete seven-family linked cluster must be retained")
    provenance = json.loads(provenance_path.read_text())
    for key in ("common_generation_profile", "common_score_profile", "common_runtime_profile"):
        if provenance.get(key) != protocol[key]:
            raise ValueError("Held-out model, prompt, numerical or hardware profile differs from the frozen development profile")
    retrieval_run = json.loads(retrieval_path.read_text())
    runtime = audit_merged(score, provenance, queries, retrieval_run, plan, protocol_record)
    policy_rows, per_query, per_intent, diagnostics, candidate_diagnostics = [], [], [], [], []
    all_intents, utility = {}, {}
    for policy in POLICIES:
        calls = EXPECTED_CALLS[policy]
        if replay["policies"][policy]["calls_per_input"] != [calls]:
            raise ValueError("Policy call budget changed")
        n_seeds = replay["policies"][policy]["random_seed_count"]
        if n_seeds != (10 if policy == "random" else 1):
            raise ValueError("The frozen random-policy realization count changed")
        seed_intents, input_metrics = [], defaultdict(list)
        for offset in range(n_seeds):
            metrics = {}
            for q in queries:
                seed = query_seed(q.query_id, replay["seed"], offset)
                result = rerank(q, policy, seed, 10)
                m = evaluate_ranking(q, result.ranking)
                arithmetic_check(q, result.ranking, m)
                if result.verifier_calls != calls:
                    raise ValueError("Actual replay violated a logical verifier budget")
                metrics[q.query_id] = m
                input_metrics[q.query_id].append(m)
                if policy in SELECTORS:
                    d = third_check_diagnostic(q, policy, 10, seed)
                    chosen = [r for r in d["candidates"] if r["selected"]]
                    helpful = sum(r["isolated_ap10_delta"] > EPS for r in chosen)
                    harmful = sum(r["isolated_ap10_delta"] < -EPS for r in chosen)
                    diagnostics.append({"policy": policy, "seed_offset": offset, "query_id": q.query_id,
                        "intent_id": q.intent_id, "selected_helpful": helpful, "selected_harmful": harmful,
                        "selected_neutral": 10-helpful-harmful,
                        "available_helpful": sum(r["isolated_ap10_delta"] > EPS for r in d["candidates"]),
                        "baseline_two_view_ap10": d["baseline_ap10"],
                        "isolated_selected_delta_sum": sum(r["isolated_ap10_delta"] for r in chosen),
                        "joint_ap10_delta": m["ap10"]-d["baseline_ap10"]})
                    candidate_diagnostics.extend({"policy": policy, "seed_offset": offset,
                        "query_id": q.query_id, **r} for r in d["candidates"])
            intents = aggregate_intents(queries, metrics)
            if any(r["wordings"] != 6 for r in intents.values()):
                raise ValueError("Incomplete wording family")
            seed_intents.append(intents)
        merged = {}
        for intent in seed_intents[0]:
            row = dict(seed_intents[0][intent])
            for key in row:
                if key not in ("reference_group", "wordings"):
                    row[key] = statistics.mean(r[intent][key] for r in seed_intents)
                    same(row[key], replay["policies"][policy]["intent_metrics"][intent][key])
            merged[intent] = row
            per_intent.append({"policy": policy, "intent_id": intent, "verifier_calls": calls, **row})
        summary = summarize(merged)
        for key, value in summary.items():
            same(value, replay["policies"][policy]["summary"][key])
        policy_rows.append({"policy": policy, "verifier_calls_per_input": calls,
                            "random_seed_count": n_seeds, **summary})
        all_intents[policy] = merged
        for q in queries:
            ms = input_metrics[q.query_id]
            per_query.append({"policy": policy, "query_id": q.query_id, "intent_id": q.intent_id,
                "reference_group": q.reference_group, "verifier_calls_per_input": calls,
                **{key: statistics.mean(r[key] for r in ms) for key in ms[0]}})
        if policy in SELECTORS:
            ds = [r for r in diagnostics if r["policy"] == policy]
            base = {r["query_id"]: r["available_helpful"] for r in ds}
            utility[policy] = {"mean_selected_helpful": statistics.mean(r["selected_helpful"] for r in ds),
                "mean_selected_harmful": statistics.mean(r["selected_harmful"] for r in ds),
                "mean_selected_neutral": statistics.mean(r["selected_neutral"] for r in ds),
                "zero_isolated_help_inputs": sum(v == 0 for v in base.values()),
                "available_isolated_helpful_updates": sum(base.values()),
                "mean_joint_ap10_delta": statistics.mean(r["joint_ap10_delta"] for r in ds),
                "nonadditive_realizations": sum(abs(r["joint_ap10_delta"]-r["isolated_selected_delta_sum"]) > EPS for r in ds),
                "seed_realizations_per_input": n_seeds}
    contrasts = {}
    for control in ("random", "entropy", "head_margin"):
        for metric in ("mean_ap10", "worst_wording_ap10"):
            key = f"disagreement_minus_{control}:{metric}"
            saved = replay["comparisons"][key]
            if (saved["reference_groups"] != 123 or saved["bootstrap_replicates"] != 2000 or
                    saved["bootstrap_seed"] != 586):
                raise ValueError("Frozen intervals require 123 paired clusters and 2,000 replicates at seed 586")
            recomputed = paired_group_bootstrap(all_intents["disagreement"], all_intents[control], metric, 2000, saved["bootstrap_seed"])
            same(recomputed["difference"], saved["difference"])
            for a, b in zip(recomputed["ci95"], saved["ci95"]):
                same(a, b)
            contrasts[key] = saved
    decision = frozen_decision(contrasts)
    primary_keys = [f"disagreement_minus_{c}:worst_wording_ap10" for c in CONTROLS]
    primary_keys.append("disagreement_minus_entropy:mean_ap10")
    primary_contrasts = {key:contrasts[key] for key in primary_keys}
    secondary = {}
    for control in PLAN_RULES["secondary_cost_controls"]:
        secondary[control] = {"scope": "Prespecified secondary descriptive cost comparison; excluded from the primary decision",
            "logical_checks": {"disagreement":50, "control":EXPECTED_CALLS[control],
                               "ratio":50/EXPECTED_CALLS[control]},
            "contrasts": {metric: paired_group_bootstrap(all_intents["disagreement"], all_intents[control], metric, 2000, 586)
                          for metric in ("mean_ap10", "worst_wording_ap10")}}
    by_input = defaultdict(dict)
    for row in per_query:
        by_input[row["query_id"]][row["policy"]] = row
    source_inputs = {r["query_id"]: r for r in jsonl(Path(provenance["source_retrieval"]["retrieval_manifest"]))}
    errors = []
    for qid, methods in by_input.items():
        d, e = methods["disagreement"], methods["entropy"]
        errors.append({"query_id": qid, "intent_id": d["intent_id"],
            "instruction": source_inputs[qid]["instruction"],
            "shortlist_hit20": d["shortlist_hit20"], "shortlist_ap10_ceiling": d["shortlist_ap10_ceiling"],
            "disagreement_ap10": d["ap10"], "entropy_ap10": e["ap10"],
            "disagreement_minus_entropy_ap10": d["ap10"]-e["ap10"],
            "disagreement_explicit_negative_rate10": d["explicit_negative_rate10"],
            "disagreement_unjudged_rate10": d["unjudged_rate10"]})
    result = {"evidence_type": "FROZEN_HELDOUT_controlled_AI_reviewed_full_gallery_experiment",
        "inputs": 774, "families": 129, "reference_groups": 123, "wordings_per_family": 6,
        "gallery_images": 109598, "failed_gallery_images": 2, "heldout_inputs_used": True,
        "development_inputs_used": False, "protocol": protocol_record,
        "analysis_plan": {"path":str(analysis_plan_path.resolve()), "sha256":sha256(analysis_plan_path)},
        "review_closure_gate": review_gate,
        "global_review_closure": {"path":str(closure_path.resolve()), "sha256":sha256(closure_path)},
        "reference_component_family_size_histogram": component_histogram,
        "gallery_availability": protocol["gallery"],
        "public_labels_semantically_certified": False, "fully_automatic_end_to_end_claim": False,
        "policies": {r["policy"]: {k:v for k,v in r.items() if k != "policy"} for r in policy_rows},
        "primary_contrasts": primary_contrasts, "frozen_primary_decision": decision,
        "secondary_cost_comparisons": secondary, "third_check_utility": utility,
        "third_check_scope": "Retrospective single-candidate updates; isolated utility is nonadditive and zero isolated improvement does not exclude useful combinations. Labels never enter the deployed selectors.",
        "runtime": runtime, "retrieval_runtime": retrieval_run,
        "uncertainty_scope": "Paired 95% reference-component percentile bootstrap, 2,000 replicates, conditional on the held-out metadata cohort, public relevance labels, AI-reviewed panel and realized frozen-score cache. The seven-family linked component is resampled intact and intent weighting retained with a varying denominator. Individual intervals are not simultaneous intervals; the frozen primary declaration requires all three robustness lower bounds >0 plus the mean noninferiority guard. Secondary contrasts are descriptive. Intervals omit annotation, reviewer, finite-random-seed and numerical run uncertainty. The protocol was locally frozen, not externally preregistered.",
        "random_policy_aggregation": "Compute each seed's worst-wording and range within family first, then average seed-specific family metrics. Bootstrap resamples reference groups with these seed averages held fixed; it does not separately estimate Monte Carlo uncertainty from the finite random seeds.",
        "arithmetic_validation": "Passed exact query coverage, merged/shard source hashes, score-logit-journal alignment, label mass, fixed budgets, AP ceilings, policy summaries and primary bootstrap replay.",
        "source_hashes": {"cache":sha256(score), "comparison":sha256(comparison), "merge_provenance":sha256(provenance_path),
                          "analysis_script":sha256(Path(__file__)), "policy_implementation":sha256(ROOT/'src/budgeted_cir.py')}}
    dump(out / "analysis_summary.json", result)
    dump(out / "primary_decision.json", {"protocol":protocol_record, **decision})
    dump(out / "secondary_cost_comparisons.json", {"protocol":protocol_record, "comparisons":secondary})
    csv_rows(out / "policy_metrics.csv", policy_rows)
    csv_rows(out / "per_query_policy_metrics.csv", per_query)
    csv_rows(out / "per_intent_policy_metrics.csv", per_intent)
    csv_rows(out / "third_check_per_query.csv", diagnostics)
    csv_rows(out / "third_check_candidate_diagnostics.csv", candidate_diagnostics)
    dump(out / "error_cases.json", {"largest_disagreement_losses_against_entropy":sorted(errors,key=lambda r:r['disagreement_minus_entropy_ap10'])[:20],
        "largest_disagreement_gains_against_entropy":sorted(errors,key=lambda r:r['disagreement_minus_entropy_ap10'],reverse=True)[:20],
        "zero_positive_shortlist_inputs":[r for r in errors if r['shortlist_hit20']==0]})
    make_figure(out, policy_rows, contrasts)
    lines = ["# Frozen full-gallery HELD-OUT experiment", "",
        "Actual frozen-model results on **129 held-out families, 774 incoming wording inputs, 123 linked reference components and 109,598 decoded gallery images**. There are 122 single-family components and one seven-family component; all component members remain together in resampling. No development queries enter this held-out result table.", "",
        "The verifier uses an AI-assisted source-only reviewed/corrected paraphrase panel. Public relevance labels remain unchanged and are not independently human-certified. The locally frozen protocol evaluates a controlled inference experiment; it does not establish fully automatic rewrite generation or general relevance calibration. All eight source-only review ledgers closed before analysis accessed model outcomes.", "",
        "Two official gallery images were unavailable. Every held-out reference and positive was present; six inputs had unavailable annotated negative images, with the public labels retained.", "",
        "| Policy | Checks/input | Mean AP@10 | Worst-wording AP@10 | AP range | Explicit negatives@10 | Unjudged@10 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in policy_rows:
        lines.append(f"| {r['policy']} | {r['verifier_calls_per_input']} | {100*r['mean_ap10']:.3f} | {100*r['worst_wording_ap10']:.3f} | {100*r['ap10_range']:.3f} | {100*r['explicit_negative_rate10']:.3f} | {100*r['unjudged_rate10']:.3f} |")
    coverage = policy_rows[0]
    lines += ["",f"Percentages are reported throughout. Common shortlist positive hit@20: {100*coverage['shortlist_hit20']:.3f}%; positive recall@20: {100*coverage['shortlist_positive_recall20']:.3f}%; AP@10 ceiling: {100*coverage['shortlist_ap10_ceiling']:.3f}%.","",
        "| Frozen paired contrast | Metric | Difference, pp | 95% paired cluster interval, pp |",
        "|---|---|---:|---|"]
    for key,c in primary_contrasts.items():
        contrast,metric=key.split(':');lo,hi=c['ci95']
        lines.append(f"| {contrast} | {metric} | {100*c['difference']:.3f} | [{100*lo:.3f}, {100*hi:.3f}] |")
    lines += ["", "Frozen decision", "",
        f"The joint three-control worst-wording criterion is {'MET' if decision['joint_all_three_worst_wording_criterion_met'] else 'NOT MET'}. The mean AP@10 noninferiority guard against entropy, with margin −1 percentage point, is {'MET' if decision['mean_entropy_noninferiority_lower_bound_passes'] else 'NOT MET'}. The overall frozen criterion is {'MET' if decision['overall_frozen_criterion_met'] else 'NOT MET'}.", "",
        decision["multiplicity_rule"], "", result["uncertainty_scope"], "",
        "Secondary cost contrasts", "",
        "These contrasts were declared before outcome access and have no role in the primary decision. Logical check ratios exclude generation and untimed review effort; per-policy deployment latency was not measured.", ""]
    for control, row in secondary.items():
        for metric, c in row["contrasts"].items():
            lo, hi = c["ci95"]
            lines.append(f"D50 minus {control}: {metric} difference {100*c['difference']:.3f} pp, interval [{100*lo:.3f}, {100*hi:.3f}], at {row['logical_checks']['ratio']:.2f}× the logical verifier checks.")
    lines += ["", "Third-check usefulness", "",
        "| Selector | Helpful selected/input | Harmful selected/input | Neutral selected/input | Zero isolated-help inputs |",
        "|---|---:|---:|---:|---:|"]
    for p,d in utility.items():
        lines.append(f"| {p} | {d['mean_selected_helpful']:.3f} | {d['mean_selected_harmful']:.3f} | {d['mean_selected_neutral']:.3f} | {d['zero_isolated_help_inputs']}/774 |")
    lines += ["", result["third_check_scope"], "", "Measured execution", "",
        f"Eight workers collected {runtime['physical_verifier_judgments']:,} candidate/view judgments. Summed synchronized model-forward wall time across workers: {runtime['summed_gpu_forward_seconds']:.3f} seconds; summed preprocessing: {runtime['summed_preprocessing_seconds']:.3f} seconds; sum recorded worker wall: {runtime['sum_recorded_worker_wall_seconds']:.3f} seconds; maximum recorded worker wall: {runtime['maximum_recorded_worker_wall_seconds']:.3f} seconds. Peak allocated memory across workers: {runtime['max_peak_allocated_bytes']/2**30:.3f} GiB.", "",
        runtime["interpretation"], "",
        f"The panel contains {runtime['reviewed_rewrite_strings_edited']} documented edited rewrite strings across {runtime['inputs_with_post_edits']} inputs. Review effort was not timed. Generated-token and attempt costs include every recorded attempt. Full-vocabulary True/False answer mass averaged {runtime['label_mass']['mean']:.6f}, with minimum {runtime['label_mass']['min']:.6f}; this measures answer-label support rather than relevance calibration.", "",
        "All ten policy tables, per-query and per-intent metrics, bootstrap contrasts, error cases, counterfactual diagnostics and runtime provenance are saved alongside the standalone PNG/PDF figure. No missing query is silently skipped.", ""]
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text('\n'.join(lines))
    print(json.dumps({"status":"complete","inputs":774,"families":129,"reference_components":123,
                      "physical_judgments":46440,"overall_frozen_criterion_met":decision['overall_frozen_criterion_met'],
                      "scope":"frozen held-out controlled evaluation","output":str(out/'analysis_summary.json')},indent=2))


if __name__ == "__main__":
    main()
