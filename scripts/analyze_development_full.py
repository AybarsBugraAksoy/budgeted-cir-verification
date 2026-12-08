#!/usr/bin/env python3
"""Analyze a COMPLETE 216-input full-gallery DEVELOPMENT score experiment.

Reports exploratory paired reference-cluster intervals conditional on released
labels and AI-reviewed rewrites. No held-out or confirmatory claims are made.
Incomplete, synthetic, incompatible or unmatched model caches are rejected.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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


def audit_merged(cache_path, provenance, queries, retrieval_run):
    if (provenance.get("input_count") != 216 or provenance.get("intent_count") != 36 or
            provenance.get("reference_groups") != 36 or provenance.get("shard_count") != 4 or
            provenance.get("actual_judgment_count") != 12960 or
            provenance.get("heldout_inputs_used") is not False or
            provenance.get("full_release_index_scope") is not True or
            provenance.get("merged_cache_sha256") != sha256(cache_path)):
        raise ValueError("Merged provenance does not establish the complete actual development experiment")
    if (retrieval_run.get("n_gallery_images") != 109598 or
            retrieval_run.get("full_release_index_scope") is not True or
            retrieval_run.get("restricted_gallery") is not False or
            retrieval_run.get("heldout_inputs_used") is not False):
        raise ValueError("Expected the complete available full-release gallery, not a restricted gallery")
    intended = set(provenance["query_ids"])
    if len(intended) != 216 or intended != {q.query_id for q in queries}:
        raise ValueError("Merged cache has missing, extra or duplicate intended queries")
    plan_path = Path(provenance["shard_plan"])
    if sha256(plan_path) != provenance["shard_plan_sha256"]:
        raise ValueError("Shard plan changed after the validated merge")
    source = provenance["source_retrieval"]
    for path_key, hash_key in (("retrieval_manifest", "retrieval_manifest_sha256"),
                               ("expected_queries", "expected_queries_sha256"),
                               ("strict_manifest", "strict_manifest_sha256"),
                               ("retrieval_provenance", "retrieval_provenance_sha256")):
        if sha256(Path(source[path_key])) != source[hash_key]:
            raise ValueError("The frozen full-gallery development inputs changed after merging")
    runtimes, shard_query_ids, label_masses = [], set(), []
    for shard in provenance["shards"]:
        paths = shard_paths(shard["sources"])
        rows = jsonl(paths["scores"])
        qs = [CachedQuery.from_mapping(r) for r in rows]
        validate_cache(qs)
        if len(qs) != 54 or shard_query_ids & {q.query_id for q in qs}:
            raise ValueError("Expected four disjoint complete 54-input shards")
        shard_query_ids.update(q.query_id for q in qs)
        runtime = audit_runtime(paths, rows, qs)
        runtime["shard_id"] = shard["shard_id"]
        runtimes.append(runtime)
        for row in jsonl(paths["score_journal"]):
            result = row["result"]
            label_masses.append(min(1., math.exp(result["true_logprob"]) + math.exp(result["false_logprob"])))
    if shard_query_ids != intended or sum(r["physical_verifier_judgments"] for r in runtimes) != 12960:
        raise ValueError("Actual score shards do not cover the full intended panel")
    forward = sum(r["summed_gpu_forward_seconds"] for r in runtimes)
    preprocessing = sum(r["summed_preprocessing_seconds"] for r in runtimes)
    worker_walls = [r["scoring_wall_seconds_including_model_load"] for r in runtimes]
    return {"workers": 4, "physical_verifier_judgments": 12960,
        "gpu_name": provenance["common_runtime_profile"]["gpu_name"],
        "summed_gpu_forward_seconds": forward, "summed_preprocessing_seconds": preprocessing,
        "sum_recorded_worker_wall_seconds": sum(worker_walls),
        "maximum_recorded_worker_wall_seconds": max(worker_walls),
        "workers_resumed_before_final_summary": sum(r["latest_scoring_run_new_judgments"] != r["physical_verifier_judgments"] for r in runtimes),
        "judgments_per_summed_gpu_forward_second": 12960 / forward,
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
    fig.suptitle("Exploratory DEVELOPMENT results | 36 families, 216 inputs, 109,598 images\nAI-reviewed paraphrases and public relevance labels; no held-out confirmation", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "development_results.png", dpi=180, bbox_inches="tight")
    fig.savefig(out / "development_results.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/development_full")
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--merge-provenance", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT / "research/development_full_results.md")
    args = parser.parse_args()
    out = args.directory.resolve()
    score = args.scores or out / "model_scores.jsonl"
    comparison = args.comparison or out / "policy_comparison.json"
    provenance_path = args.merge_provenance or score.with_suffix(score.suffix + ".provenance.json")
    retrieval_path = out / "lincir/retrieval_run.json"
    for path in (score, comparison, provenance_path, retrieval_path):
        if not path.is_file():
            parser.error(f"Completed actual model data required; no results were written. Missing: {path}")
    replay = json.loads(comparison.read_text())
    if (replay.get("evidence_type") != "cached_model_scores" or replay.get("query_count") != 216 or
            replay.get("cache_sha256") != sha256(score) or set(replay["policies"]) != set(POLICIES)):
        raise ValueError("Need all ten real-cache policy results for the exact 216-input cache")
    queries = [CachedQuery.from_mapping(r) for r in jsonl(score)]
    validate_cache(queries)
    if len(queries) != 216 or len({q.intent_id for q in queries}) != 36 or len({q.reference_group for q in queries}) != 36:
        raise ValueError("Expected all 36 reference groups and all six wording inputs per family")
    provenance = json.loads(provenance_path.read_text())
    retrieval_run = json.loads(retrieval_path.read_text())
    runtime = audit_merged(score, provenance, queries, retrieval_run)
    policy_rows, per_query, per_intent, diagnostics, candidate_diagnostics = [], [], [], [], []
    all_intents, utility = {}, {}
    for policy in POLICIES:
        calls = EXPECTED_CALLS[policy]
        if replay["policies"][policy]["calls_per_input"] != [calls]:
            raise ValueError("Policy call budget changed")
        n_seeds = replay["policies"][policy]["random_seed_count"]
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
            if saved["reference_groups"] != 36 or saved["bootstrap_replicates"] != 2000:
                raise ValueError("Primary exploratory intervals require 36 paired clusters and 2,000 replicates")
            recomputed = paired_group_bootstrap(all_intents["disagreement"], all_intents[control], metric, 2000, saved["bootstrap_seed"])
            same(recomputed["difference"], saved["difference"])
            for a, b in zip(recomputed["ci95"], saved["ci95"]):
                same(a, b)
            contrasts[key] = saved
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
    result = {"evidence_type": "EXPLORATORY_controlled_AI_reviewed_DEVELOPMENT_full_gallery_experiment",
        "inputs": 216, "families": 36, "reference_groups": 36, "wordings_per_family": 6,
        "gallery_images": 109598, "failed_gallery_images": 2, "heldout_inputs_used": False,
        "public_labels_semantically_certified": False, "fully_automatic_end_to_end_claim": False,
        "policies": {r["policy"]: {k:v for k,v in r.items() if k != "policy"} for r in policy_rows},
        "primary_exploratory_contrasts": contrasts, "third_check_utility": utility,
        "third_check_scope": "Retrospective single-candidate updates; isolated utility is nonadditive and zero isolated improvement does not exclude useful combinations. Labels never enter the deployed selectors.",
        "runtime": runtime, "retrieval_runtime": retrieval_run,
        "uncertainty_scope": "Paired 95% reference-component percentile bootstrap, 2,000 replicates, conditional on this selected development cohort, public relevance labels, reviewed panel and realized frozen-score cache. Intervals do not capture annotation, reviewer or numerical run variability. Exploratory comparisons have no multiplicity correction and do not establish held-out superiority or noninferiority.",
        "random_policy_aggregation": "Compute each seed's worst-wording and range within family first, then average seed-specific family metrics. Bootstrap resamples reference groups with these seed averages held fixed; it does not separately estimate Monte Carlo uncertainty from the finite random seeds.",
        "arithmetic_validation": "Passed exact query coverage, merged/shard source hashes, score-logit-journal alignment, label mass, fixed budgets, AP ceilings, policy summaries and primary bootstrap replay.",
        "source_hashes": {"cache":sha256(score), "comparison":sha256(comparison), "merge_provenance":sha256(provenance_path),
                          "analysis_script":sha256(Path(__file__)), "policy_implementation":sha256(ROOT/'src/budgeted_cir.py')}}
    dump(out / "analysis_summary.json", result)
    csv_rows(out / "policy_metrics.csv", policy_rows)
    csv_rows(out / "per_query_policy_metrics.csv", per_query)
    csv_rows(out / "per_intent_policy_metrics.csv", per_intent)
    csv_rows(out / "third_check_per_query.csv", diagnostics)
    csv_rows(out / "third_check_candidate_diagnostics.csv", candidate_diagnostics)
    dump(out / "error_cases.json", {"largest_disagreement_losses_against_entropy":sorted(errors,key=lambda r:r['disagreement_minus_entropy_ap10'])[:20],
        "largest_disagreement_gains_against_entropy":sorted(errors,key=lambda r:r['disagreement_minus_entropy_ap10'],reverse=True)[:20],
        "zero_positive_shortlist_inputs":[r for r in errors if r['shortlist_hit20']==0]})
    make_figure(out, policy_rows, contrasts)
    lines = ["# Exploratory full-gallery DEVELOPMENT experiment", "",
        "Actual frozen-model results on **36 development families, 216 incoming wording inputs and 109,598 decoded gallery images**. Two official images were unavailable. All six wordings remain grouped per reference. No held-out inputs were used.", "",
        "The verifier uses an AI-assisted reviewed/corrected paraphrase panel. Public relevance labels remain unchanged and are not fully semantically certified. These findings are exploratory, conditional on this cohort and panel, and do not establish fully automatic end-to-end performance or held-out success.", "",
        "| Policy | Checks/input | Mean AP@10 | Worst-wording AP@10 | AP range | Explicit negatives@10 | Unjudged@10 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in policy_rows:
        lines.append(f"| {r['policy']} | {r['verifier_calls_per_input']} | {100*r['mean_ap10']:.3f} | {100*r['worst_wording_ap10']:.3f} | {100*r['ap10_range']:.3f} | {100*r['explicit_negative_rate10']:.3f} | {100*r['unjudged_rate10']:.3f} |")
    coverage = policy_rows[0]
    lines += ["",f"Percentages are reported throughout. Common shortlist positive hit@20: {100*coverage['shortlist_hit20']:.3f}%; positive recall@20: {100*coverage['shortlist_positive_recall20']:.3f}%; AP@10 ceiling: {100*coverage['shortlist_ap10_ceiling']:.3f}%.","",
        "| Exploratory paired contrast | Metric | Difference, pp | 95% paired cluster interval, pp |",
        "|---|---|---:|---|"]
    for key,c in contrasts.items():
        contrast,metric=key.split(':');lo,hi=c['ci95']
        lines.append(f"| {contrast} | {metric} | {100*c['difference']:.3f} | [{100*lo:.3f}, {100*hi:.3f}] |")
    lines += ["", result["uncertainty_scope"], "", "Third-check usefulness", "",
        "| Selector | Helpful selected/input | Harmful selected/input | Neutral selected/input | Zero isolated-help inputs |",
        "|---|---:|---:|---:|---:|"]
    for p,d in utility.items():
        lines.append(f"| {p} | {d['mean_selected_helpful']:.3f} | {d['mean_selected_harmful']:.3f} | {d['mean_selected_neutral']:.3f} | {d['zero_isolated_help_inputs']}/216 |")
    lines += ["", result["third_check_scope"], "", "Measured execution", "",
        f"Four workers collected {runtime['physical_verifier_judgments']:,} candidate/view judgments. Summed GPU forward time: {runtime['summed_gpu_forward_seconds']:.3f} GPU-seconds; summed preprocessing: {runtime['summed_preprocessing_seconds']:.3f} seconds; sum recorded worker wall: {runtime['sum_recorded_worker_wall_seconds']:.3f} seconds; maximum recorded worker wall: {runtime['maximum_recorded_worker_wall_seconds']:.3f} seconds. Peak allocated memory across workers: {runtime['max_peak_allocated_bytes']/2**30:.3f} GiB.", "",
        runtime["interpretation"], "",
        f"The panel contains {runtime['reviewed_rewrite_strings_edited']} documented edited rewrite strings across {runtime['inputs_with_post_edits']} inputs. Review effort was not timed. Generated-token and attempt costs include every recorded attempt. Full-vocabulary True/False answer mass averaged {runtime['label_mass']['mean']:.6f}, with minimum {runtime['label_mass']['min']:.6f}; this measures answer-label support rather than relevance calibration.", "",
        "All ten policy tables, per-query and per-intent metrics, bootstrap contrasts, error cases, counterfactual diagnostics and runtime provenance are saved alongside the standalone PNG/PDF figure. No missing query is silently skipped.", ""]
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text('\n'.join(lines))
    print(json.dumps({"status":"complete","inputs":216,"families":36,"physical_judgments":12960,
                      "scope":"exploratory development only","output":str(out/'analysis_summary.json')},indent=2))


if __name__ == "__main__":
    main()
