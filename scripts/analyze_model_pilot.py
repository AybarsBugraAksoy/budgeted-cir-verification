#!/usr/bin/env python3
"""Audit and summarize completed real-model pilot scores using point estimates.

Requires actual complete model scores and provenance. This never generates
scores, infers missing judgments, or reports inferential intervals from the
two-family development diagnostic. The restricted, label-enriched gallery is
explicitly distinguished from a full-gallery benchmark.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from budgeted_cir import (POLICIES, CachedQuery, aggregate_intents,
                         evaluate_ranking, normalized_binary_score, rerank,
                         summarize, third_check_diagnostic, validate_cache)

SELECTORS = ("random", "entropy", "disagreement", "boundary", "head_margin", "rank_impact")
EXPECTED_CALLS = {"retrieval": 0, "original": 20, "two_view": 40, "uniform": 60,
                  **{p: 50 for p in SELECTORS}}
EPS = 1e-12


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n")


def csv_rows(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write an empty analysis table: {path}")
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def same(a, b):
    if not math.isclose(a, b, abs_tol=EPS, rel_tol=EPS):
        raise AssertionError(f"Arithmetic audit failed: {a} != {b}")


def query_seed(query_id, seed, offset):
    return int(hashlib.sha256(query_id.encode()).hexdigest()[:16], 16) + seed + offset


def arithmetic_check(query, ranking, metrics):
    # Independently calculate AP, positive/negative/unjudged fractions and the
    # shortlist ceiling to catch corrupt caches or denominator mistakes.
    hits, numerator = 0, 0.
    for position, candidate in enumerate(ranking[:10], 1):
        if candidate in query.positives:
            hits += 1
            numerator += hits / position
    same(metrics["ap10"], numerator / min(10, len(query.positives)))
    same(hits / 10 + metrics["explicit_negative_rate10"] + metrics["unjudged_rate10"], 1.)
    if not 0 <= metrics["ap10"] <= metrics["shortlist_ap10_ceiling"] + EPS <= 1. + EPS:
        raise AssertionError("AP violates its known-positive shortlist ceiling")


def audit_scored_rewrite_panel(paths, generated, queries):
    """Verify every source-only editorial change without calling it generation."""
    scored = jsonl(paths["scored_rewrites"])
    source = {r["query_id"]: r for r in generated}
    target = {r["query_id"]: r for r in scored}
    if len(target) != len(scored) or set(target) != {q.query_id for q in queries}:
        raise ValueError("Scored rewrite panel has incomplete or duplicate query coverage")
    edited_strings, edited_inputs = 0, 0
    controlled = paths["scored_rewrites"].resolve() != paths["rewrites"].resolve()
    for qid, row in target.items():
        base = source[qid]
        unchanged_fields = set(base) - {"rewrites", "rewrite_provenance"}
        if any(row.get(key) != base[key] for key in unchanged_fields):
            raise ValueError("Reviewed panel changed a source instruction, shortlist, label or other input field")
        if len(row["rewrites"]) != 2 or len(set([row["instruction"], *row["rewrites"]])) != 3:
            raise ValueError("Scored panel needs two distinct rewrites for each input")
        if not controlled:
            if row["rewrites"] != base["rewrites"]:
                raise ValueError("Unreviewed panel differs from its model generation")
            continue
        p = row["rewrite_provenance"]
        edit = p.get("post_edit", {})
        source_hash = hashlib.sha256(row["instruction"].encode()).hexdigest()
        if (edit.get("source_file_sha256") != sha256(paths["rewrites"]) or
                edit.get("source_model_rewrites") != base["rewrites"] or
                edit.get("source_instruction_sha256") != source_hash or
                edit.get("benchmark_wordings_substituted") is not False or
                edit.get("candidate_labels_changed") is not False or
                not edit.get("reviewer")):
            raise ValueError("Reviewed panel lacks a valid source-only post-edit ledger")
        for key in ("source_query_id", "source_instruction_sha256", "generator_id",
                    "generator_revision", "generator_run_fingerprint", "raw_response_sha256"):
            if p.get(key) != base["rewrite_provenance"].get(key):
                raise ValueError("Post-editing altered the underlying generation provenance")
        reconstructed = list(base["rewrites"])
        seen_views = set()
        for change in edit.get("edits", []):
            index = change["view_index"] - 1
            if (index not in (0, 1) or index in seen_views or
                    change["before"] != reconstructed[index] or
                    not change.get("after") or not change.get("reason")):
                raise ValueError("Malformed or inconsistent documented rewrite edit")
            seen_views.add(index)
            reconstructed[index] = change["after"]
        if reconstructed != row["rewrites"]:
            raise ValueError("Scored rewrites cannot be reconstructed from the recorded edits")
        changed = sum(a != b for a, b in zip(base["rewrites"], row["rewrites"]))
        edited_strings += changed
        edited_inputs += int(changed > 0)
    review = None
    if controlled:
        if not paths["review"].is_file():
            raise ValueError("The controlled reviewed panel requires its review ledger")
        review = json.loads(paths["review"].read_text())
        if (review["source_generation_sha256"] != sha256(paths["rewrites"]) or
                review["source_sha256"] != sha256(paths["scored_rewrites"]) or
                review["rewrites_edited"] != edited_strings or
                review["passed_for_diagnostic_scoring"] is not True):
            raise ValueError("Overall rewrite review does not match the scored panel")
    return {"panel_type": "controlled_AI_assisted_reviewed_paraphrases" if controlled else "unfiltered_frozen_model_rewrites",
            "fully_automatic_end_to_end_evaluation": not controlled,
            "source_generated_rewrite_file": str(paths["rewrites"]),
            "scored_rewrite_file": str(paths["scored_rewrites"]),
            "reviewed_rewrite_strings_edited": edited_strings,
            "inputs_with_post_edits": edited_inputs,
            "review_ledger_sha256": sha256(paths["review"]) if controlled else None,
            "reviewer": review.get("reviewer") if review else None,
            "review_effort_timed": False,
            "interpretation": "Documented AI-assisted source-instruction corrections support a controlled allocation diagnostic; independent human semantic certification and automatic deployment performance are not established" if controlled else "Actual model-generated rewrites; semantic equivalence still requires separate review"}


def audit_runtime(paths, cache_rows, queries):
    scoring_summary = json.loads(paths["score_summary"].read_text())
    scoring_provenance = json.loads(paths["score_provenance"].read_text())
    rewrite_summary = json.loads(paths["rewrite_summary"].read_text())
    rewrite_provenance = json.loads(paths["rewrite_provenance"].read_text())
    if scoring_provenance["configuration"]["input_sha256"] != sha256(paths["scored_rewrites"]):
        raise ValueError("Selected rewrite file is not the scorer's actual input")
    if rewrite_provenance["configuration"]["input_sha256"] != sha256(paths["retrieval"]):
        raise ValueError("Rewrite generation was not bound to the actual retrieved-input manifest")
    generated = jsonl(paths["rewrites"])
    rewrite_journal = jsonl(paths["rewrite_journal"])
    attempts_path = paths["rewrites"].with_suffix(paths["rewrites"].suffix + ".attempts.jsonl")
    if attempts_path.exists():
        generation_attempts = jsonl(attempts_path)
        generation_cost_source = "all_model_generation_attempts_journal"
    elif any(r.get("attempts") for r in rewrite_journal):
        generation_attempts = [attempt for row in rewrite_journal for attempt in row.get("attempts", [row])]
        generation_cost_source = "nested_attempts_in_successful_generation_journal"
    else:
        generation_attempts = rewrite_journal
        generation_cost_source = "successful_generation_journal_only; no separate attempt journal available"
    journals = jsonl(paths["score_journal"])
    batches = jsonl(paths["score_batches"])
    expected = len(queries) * 60
    if len(journals) != expected or sum(r["batch_size"] for r in batches) != expected:
        raise ValueError("Actual judgment journal or batch counts are incomplete")
    expected_keys = {(q.query_id, sig, v) for q in queries for sig in q.candidate_ids for v in range(3)}
    actual = {(r["query_id"], r["candidate_id"], r["view_index"]) for r in journals}
    if len(actual) != len(journals) or actual != expected_keys:
        raise ValueError("Judgment journal does not cover the exact score tensor")
    by_query = {q.query_id: q for q in queries}
    score_grid = {(q.query_id, sig, view): q.scores[i][view]
                  for q in queries for i, sig in enumerate(q.candidate_ids) for view in range(3)}
    tokens, image_grids, label_ids, probabilities = [], Counter(), set(), []
    label_masses, mass_clamped_roundoff = [], 0
    fingerprint = scoring_provenance["run_fingerprint"]
    if any(r.get("run_fingerprint") != fingerprint for r in cache_rows + batches):
        raise ValueError("Cache, batch statistics and provenance must share a run fingerprint")
    for row in journals:
        if row["run_fingerprint"] != fingerprint:
            raise ValueError("Mixed model provenance in judgment journal")
        result = row["result"]
        p = normalized_binary_score(result["true_logit"], result["false_logit"])
        same(result["score"], p)
        same(score_grid[(row["query_id"], row["candidate_id"], row["view_index"])], p)
        probabilities.append(p)
        log_true, log_false = result["true_logprob"], result["false_logprob"]
        if not all(math.isfinite(x) and x <= 1e-6 for x in (log_true, log_false)):
            raise ValueError("Full-vocabulary answer log probabilities are invalid")
        label_mass = math.exp(log_true) + math.exp(log_false)
        if not math.isfinite(label_mass) or not 0 <= label_mass <= 1. + 1e-6:
            raise ValueError("True/False mass must lie in [0,1] within float32 roundoff")
        if label_mass > 1.:
            mass_clamped_roundoff += 1
            label_mass = 1.
        assert 0 <= label_mass <= 1.
        label_masses.append(label_mass)
        tokens.append(result["input_tokens"])
        for grid in result["image_grid_thw"]:
            image_grids[",".join(map(str, grid))] += 1
        label_ids.add(json.dumps(result["label_token_ids"], sort_keys=True))
        if result.get("top_logprobs_truncation") is not False:
            raise ValueError("Actual scores must use complete answer-label logits")
    if len(label_ids) != 1:
        raise ValueError("Answer label token IDs vary unexpectedly across judgments")
    if sum(image_grids.values()) != 2 * expected:
        raise ValueError("Each verifier judgment must record two actual image grids")
    if len(cache_rows) != scoring_summary["complete_inputs"] or scoring_summary["successful_judgments"] != expected:
        raise ValueError("Scoring summary disagrees with completed cache")
    if set(r["query_id"] for r in generated) != set(by_query) or len(generated) != len(queries):
        raise ValueError("Generated rewrites must cover exactly the incoming inputs")
    rewrite_by_query = {r["query_id"]: r for r in rewrite_journal}
    for row in generated:
        p = row["rewrite_provenance"]
        if (p.get("source_query_id") != row["query_id"] or
                p.get("source_instruction_sha256") != hashlib.sha256(row["instruction"].encode()).hexdigest() or
                p.get("benchmark_paraphrases_used") is not False or
                p.get("image_input_used") is not False):
            raise ValueError("Rewrite provenance fails input-only generation checks")
        if len(row["rewrites"]) != 2 or len(set([row["instruction"], *row["rewrites"]])) != 3:
            raise ValueError("Need two distinct internal rewrites for each input")
        actual_generation = rewrite_by_query[row["query_id"]]
        if (row["rewrites"] != actual_generation["rewrites"] or
                p.get("generator_run_fingerprint") != rewrite_provenance["run_fingerprint"] or
                p.get("raw_response_sha256") != hashlib.sha256(actual_generation["raw_response"].encode()).hexdigest()):
            raise ValueError("Scored rewrites differ from their saved model-generation journal")
    if len(rewrite_journal) != len(queries) or rewrite_summary["rewrite_count"] != 2*len(queries):
        raise ValueError("Rewrite journal or summary is incomplete")
    if any(r["run_fingerprint"] != rewrite_provenance["run_fingerprint"] for r in rewrite_journal):
        raise ValueError("Rewrite journal and provenance fingerprints differ")
    rewrite_panel = audit_scored_rewrite_panel(paths, generated, queries)
    if (not generation_attempts or any(r.get("run_fingerprint") != rewrite_provenance["run_fingerprint"]
                                       for r in generation_attempts)):
        raise ValueError("Generation attempts do not match the selected rewrite provenance")
    attempt_counts = Counter(r["query_id"] for r in generation_attempts)
    if set(attempt_counts) != set(by_query):
        raise ValueError("Generation-attempt costs must cover exactly the incoming inputs")
    if any(not r.get("stats") for r in generation_attempts):
        raise ValueError("Generation attempts lack measured runtime/token statistics")
    forward = sum(r["gpu_forward_seconds"] for r in batches)
    preprocessing = sum(r["preprocessing_seconds"] for r in batches)
    model_runtime = scoring_summary["model_runtime"]
    scoring_phase_wall = scoring_summary["wall_seconds"] - model_runtime["model_load_seconds"]
    wall_judgments = scoring_summary.get("new_judgments", expected)
    if min(forward, scoring_phase_wall) <= 0:
        raise ValueError("Invalid measured scoring runtimes")
    return {"physical_verifier_judgments": expected, "score_batches": len(batches),
            "rewrite_panel": rewrite_panel,
            "batch_size_histogram": dict(sorted(Counter(str(r["batch_size"]) for r in batches).items())),
            "gpu_name": model_runtime["gpu_name"],
            "gpu_total_memory_bytes": model_runtime["gpu_total_memory_bytes"],
            "packages": scoring_provenance["configuration"]["packages"],
            "model_id": scoring_provenance["configuration"]["model_id"],
            "model_revision": scoring_provenance["configuration"]["model_revision"],
            "dtype": scoring_provenance["configuration"]["dtype"],
            "attention_implementation": scoring_provenance["configuration"]["attention_implementation"],
            "image_min_pixels": scoring_provenance["configuration"]["min_pixels"],
            "image_max_pixels": scoring_provenance["configuration"]["max_pixels"],
            "scoring_wall_seconds_including_model_load": scoring_summary["wall_seconds"],
            "scoring_model_load_seconds": model_runtime["model_load_seconds"],
            "scoring_phase_wall_seconds_excluding_model_load": scoring_phase_wall,
            "latest_scoring_run_new_judgments": wall_judgments,
            "scoring_wall_scope": "Most recent scorer process; summed forward statistics cover all successful journaled batches, including resumed processes if any",
            "summed_gpu_forward_seconds": forward,
            "summed_preprocessing_seconds": preprocessing,
            "judgments_per_gpu_forward_second": expected / forward,
            "judgments_per_scoring_phase_wall_second": wall_judgments / scoring_phase_wall,
            "peak_memory_allocated_bytes": max(r["peak_memory_allocated_bytes"] for r in batches),
            "peak_memory_reserved_bytes": max(r["peak_memory_reserved_bytes"] for r in batches),
            "scoring_input_token_min": min(tokens), "scoring_input_token_max": max(tokens),
            "scoring_input_token_mean": statistics.mean(tokens),
            "scoring_image_grid_thw_histogram": dict(sorted(image_grids.items())),
            "label_token_ids": json.loads(next(iter(label_ids))),
            "score_min": min(probabilities), "score_max": max(probabilities),
            "score_mean": statistics.mean(probabilities),
            "full_vocabulary_true_false_mass": {
                "definition": "exp(saved true_logprob) + exp(saved false_logprob), before conditional binary renormalization",
                "judgments": len(label_masses), "min": min(label_masses),
                "median": statistics.median(label_masses), "mean": statistics.mean(label_masses),
                "max": max(label_masses),
                "count_below_0_1": sum(x < .1 for x in label_masses),
                "count_below_0_5": sum(x < .5 for x in label_masses),
                "tiny_float32_roundoff_overshoots_clamped": mass_clamped_roundoff,
                "interpretation": "Mass assigned to the two answer labels in the unconstrained vocabulary distribution; a diagnostic of the conditional binary score, not a relevance-calibration estimate"},
            "rewrite_generation_inputs": len(generated), "rewrites_generated": 2*len(generated),
            "n_generation_attempts": len(generation_attempts),
            "n_retry_inputs": sum(n > 1 for n in attempt_counts.values()),
            "generation_attempt_count_by_input": dict(sorted(attempt_counts.items())),
            "rejected_generation_attempts": sum(bool(r.get("violations")) for r in generation_attempts),
            "rewrite_generation_cost_source": generation_cost_source,
            "rewrite_generation_attempt_journal_sha256": sha256(attempts_path) if attempts_path.exists() else None,
            "rewrite_generation_wall_seconds_including_model_load": rewrite_summary["wall_seconds"],
            "rewrite_generation_gpu_seconds": sum(r["stats"]["elapsed_seconds"] for r in generation_attempts),
            "rewrite_input_tokens": sum(r["stats"]["input_tokens"] for r in generation_attempts),
            "rewrite_generated_tokens": sum(r["stats"]["generated_tokens"] for r in generation_attempts),
            "score_run_fingerprint": fingerprint,
            "rewrite_run_fingerprint": rewrite_provenance["run_fingerprint"],
            "cost_interpretation": "The physical cache computes all 60 judgments per input. Policy call budgets are replayed logical verifier judgments, exclude rewrite generation and AI-assisted review effort, and are not measured per-policy deployment latencies."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=ROOT / "results/model_pilot")
    parser.add_argument("--scores", type=Path, help="Completed actual score JSONL; associated scoring journals/provenance are derived from this path")
    parser.add_argument("--policy-comparison", type=Path, help="Replay output generated from exactly the selected score cache")
    parser.add_argument("--rewrites", type=Path, help="Unmodified model-generated source JSONL; associated generation journals/provenance are derived from this path")
    parser.add_argument("--scored-rewrites", type=Path, help="Optional AI-assisted reviewed panel actually scored; --rewrites remains its unmodified model-generation source")
    parser.add_argument("--rewrite-review", "--review-file", dest="rewrite_review", type=Path, help="Overall review ledger for an edited panel; defaults to pilot-dir/rewrite_review.json")
    parser.add_argument("--report", type=Path, default=ROOT / "research/model_pilot_results.md")
    args = parser.parse_args()
    out = args.pilot_dir.resolve()
    rewrites_path = args.rewrites.resolve() if args.rewrites else out / "generated_rewrites.jsonl"
    scored_rewrites_path = args.scored_rewrites.resolve() if args.scored_rewrites else rewrites_path
    score_path = args.scores.resolve() if args.scores else out / "model_scores.jsonl"
    comparison_path = args.policy_comparison.resolve() if args.policy_comparison else out / "policy_comparison.json"
    paths = {"policies": comparison_path, "scores": score_path,
             "plan": out / "pilot_plan.json", "retrieval": out / "lincir/retrieval_manifest.jsonl",
             "retrieval_run": out / "lincir/retrieval_run.json",
             "rewrites": rewrites_path,
             "scored_rewrites": scored_rewrites_path,
             "rewrite_provenance": rewrites_path.with_suffix(rewrites_path.suffix + ".provenance.json"),
             "rewrite_summary": rewrites_path.with_suffix(rewrites_path.suffix + ".summary.json"),
             "rewrite_journal": rewrites_path.with_suffix(rewrites_path.suffix + ".judgments.jsonl"),
             "score_provenance": score_path.with_suffix(score_path.suffix + ".provenance.json"),
             "score_summary": score_path.with_suffix(score_path.suffix + ".summary.json"),
             "score_journal": score_path.with_suffix(score_path.suffix + ".judgments.jsonl"),
             "score_batches": score_path.with_suffix(score_path.suffix + ".batches.jsonl")}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        parser.error("Completed real-model inputs are required; no analysis was written. Missing: " + ", ".join(missing))
    paths["review"] = args.rewrite_review.resolve() if args.rewrite_review else out / "rewrite_review.json"
    replay = json.loads(paths["policies"].read_text())
    if replay.get("evidence_type") != "cached_model_scores":
        raise ValueError("This analysis refuses synthetic engineering fixtures")
    cache_rows = jsonl(paths["scores"])
    queries = [CachedQuery.from_mapping(r) for r in cache_rows]
    validate_cache(queries)
    if len(queries) != 12 or len({q.intent_id for q in queries}) != 2:
        raise ValueError("This report is specific to the two-family / twelve-input pilot")
    same(replay["query_count"], len(queries))
    if replay["cache_sha256"] != sha256(paths["scores"]):
        raise ValueError("Policy comparison was generated from a different score cache")
    if set(replay["policies"]) != set(POLICIES) or replay["rechecks"] != 10:
        raise ValueError("Need all ten prescribed policies and ten extra checks")
    plan = json.loads(paths["plan"].read_text())
    retrieval_run = json.loads(paths["retrieval_run"].read_text())
    retrieval_rows = jsonl(paths["retrieval"])
    if plan["requested_gallery_size"] != 1500 or retrieval_run["n_gallery_images"] != 1500:
        raise ValueError("Gallery differs from the declared 1,500-image pilot")
    retrieved = {r["query_id"]: r for r in retrieval_rows}
    if set(retrieved) != {q.query_id for q in queries}:
        raise ValueError("Retrieval and verification query coverage differ")
    for q in queries:
        r = retrieved[q.query_id]
        if r.get("split") != "development" or tuple(r["candidate_ids"]) != q.candidate_ids:
            raise ValueError("Verification pool differs from actual development retrieval")
        if r["reference_signature"] in q.candidate_ids:
            raise ValueError("The reference image must be excluded from its shortlist")
    runtime = audit_runtime(paths, cache_rows, queries)

    policy_rows, per_query_rows, per_seed_rows, per_intent_rows = [], [], [], []
    diagnostic_rows, candidate_diagnostic_rows, diagnostic_summary = [], [], {}
    summaries = {}
    for policy in POLICIES:
        expected_calls = EXPECTED_CALLS[policy]
        if replay["policies"][policy]["calls_per_input"] != [expected_calls]:
            raise ValueError(f"Unexpected call accounting for {policy}")
        seed_count = replay["policies"][policy]["random_seed_count"]
        if policy != "random" and seed_count != 1:
            raise ValueError("Only the random selector should have multiple realizations")
        seed_intents, by_query_metrics = [], defaultdict(list)
        for offset in range(seed_count):
            metrics = {}
            for q in queries:
                seed = query_seed(q.query_id, replay["seed"], offset)
                result = rerank(q, policy, seed=seed, recheck_count=10)
                m = evaluate_ranking(q, result.ranking)
                arithmetic_check(q, result.ranking, m)
                if result.verifier_calls != expected_calls:
                    raise ValueError("Policy violated its verifier call budget")
                metrics[q.query_id] = m
                by_query_metrics[q.query_id].append(m)
                per_seed_rows.append({"policy": policy, "seed_offset": offset,
                                      "query_id": q.query_id, "intent_id": q.intent_id,
                                      "reference_group": q.reference_group,
                                      "verifier_calls": expected_calls, **m})
                if policy in SELECTORS:
                    d = third_check_diagnostic(q, policy, count=10, seed=seed)
                    selected = [x for x in d["candidates"] if x["selected"]]
                    helpful = sum(x["isolated_ap10_delta"] > EPS for x in selected)
                    harmful = sum(x["isolated_ap10_delta"] < -EPS for x in selected)
                    neutral = 10 - helpful - harmful
                    available_helpful = sum(x["isolated_ap10_delta"] > EPS for x in d["candidates"])
                    isolated_sum = sum(x["isolated_ap10_delta"] for x in selected)
                    joint_delta = m["ap10"] - d["baseline_ap10"]
                    diagnostic_rows.append({"policy": policy, "seed_offset": offset,
                        "query_id": q.query_id, "intent_id": q.intent_id,
                        "baseline_two_view_ap10": d["baseline_ap10"],
                        "selected_helpful": helpful, "selected_harmful": harmful,
                        "selected_neutral": neutral, "available_helpful": available_helpful,
                        "isolated_selected_delta_sum": isolated_sum, "joint_selected_ap10_delta": joint_delta,
                        "joint_minus_isolated_sum": joint_delta - isolated_sum})
                    for c in d["candidates"]:
                        candidate_diagnostic_rows.append({"policy": policy, "seed_offset": offset,
                                                         "query_id": q.query_id, **c})
                    if helpful + harmful + neutral != 10 or helpful > available_helpful:
                        raise AssertionError("Invalid third-check utility counts")
            intents = aggregate_intents(queries, metrics)
            if any(r["wordings"] != 6 for r in intents.values()):
                raise ValueError("Each family must contain all six incoming wordings")
            seed_intents.append(intents)
        merged = {}
        for intent in seed_intents[0]:
            merged[intent] = dict(seed_intents[0][intent])
            for key in merged[intent]:
                if key not in ("reference_group", "wordings"):
                    merged[intent][key] = statistics.mean(s[intent][key] for s in seed_intents)
            for key, value in merged[intent].items():
                if key not in ("reference_group", "wordings"):
                    same(value, replay["policies"][policy]["intent_metrics"][intent][key])
            per_intent_rows.append({"policy": policy, "intent_id": intent,
                                   "verifier_calls_per_input": expected_calls, **merged[intent]})
        summary = summarize(merged)
        for key, value in summary.items():
            same(value, replay["policies"][policy]["summary"][key])
        summaries[policy] = summary
        policy_rows.append({"policy": policy, "verifier_calls_per_input": expected_calls,
                            "random_seed_count": seed_count, **summary})
        for q in queries:
            ms = by_query_metrics[q.query_id]
            per_query_rows.append({"policy": policy, "query_id": q.query_id,
                "intent_id": q.intent_id, "reference_group": q.reference_group,
                "verifier_calls_per_input": expected_calls, "seed_realizations": seed_count,
                **{key: statistics.mean(x[key] for x in ms) for key in ms[0]}})
        if policy in SELECTORS:
            ds = [r for r in diagnostic_rows if r["policy"] == policy]
            by_input = defaultdict(list)
            for row in ds:
                by_input[row["query_id"]].append(row)
            available_by_input = {qid: rows[0]["available_helpful"] for qid, rows in by_input.items()}
            total_helpful = sum(r["selected_helpful"] for r in ds) / seed_count
            total_available = sum(available_by_input.values())
            diagnostic_summary[policy] = {
                "inputs": len(by_input), "seed_realizations_per_input": seed_count,
                "selected_candidates_per_input": 10,
                "mean_selected_helpful_per_input": statistics.mean(r["selected_helpful"] for r in ds),
                "mean_selected_harmful_per_input": statistics.mean(r["selected_harmful"] for r in ds),
                "mean_selected_neutral_per_input": statistics.mean(r["selected_neutral"] for r in ds),
                "available_helpful_candidate_checks_across_inputs": total_available,
                "selected_helpful_checks_across_inputs_seed_average": total_helpful,
                "fraction_available_helpful_selected": total_helpful / total_available if total_available else None,
                "inputs_with_zero_available_helpful_check": sum(n == 0 for n in available_by_input.values()),
                "inputs_with_any_available_helpful_check": sum(n > 0 for n in available_by_input.values()),
                "mean_joint_ap10_delta_from_two_view": statistics.mean(r["joint_selected_ap10_delta"] for r in ds),
                "mean_isolated_selected_delta_sum": statistics.mean(r["isolated_selected_delta_sum"] for r in ds),
                "nonadditive_input_realizations": sum(abs(r["joint_minus_isolated_sum"]) > EPS for r in ds)}

    comparisons = {}
    for a, b in [("disagreement", p) for p in ("random", "entropy", "boundary", "head_margin", "rank_impact")]:
        comparisons[a + "_minus_" + b] = {key: summaries[a][key] - summaries[b][key]
                                         for key in summaries[a]}
    for p in SELECTORS:
        comparisons[p + "_minus_two_view"] = {key: summaries[p][key] - summaries["two_view"][key]
                                               for key in summaries[p]}
    reference_groups = len({q.reference_group for q in queries})
    reproducibility_path = out / "original_score_reproducibility.json"
    reproducibility = json.loads(reproducibility_path.read_text()) if reproducibility_path.exists() else None
    controlled = runtime["rewrite_panel"]["panel_type"] == "controlled_AI_assisted_reviewed_paraphrases"
    summary = {"evidence_type": "completed_controlled_AI_assisted_reviewed_allocation_diagnostic" if controlled else "completed_frozen_model_development_diagnostic",
        "families": 2, "incoming_instructions": 12, "wordings_per_family": 6,
        "reference_groups": reference_groups, "gallery_images": 1500,
        "restricted_gallery": True, "label_enriched_gallery": True,
        "full_gallery_performance_claim": False,
        "inferential_statistics": "No population confidence intervals, p-values or significance claims: only two selected development families. Bootstrap objects in policy_comparison.json are intentionally not reported.",
        "estimand": "Equal-weight mean over six wordings within each family, then equal-weight over two families. Worst AP and AP range computed within family; random metrics computed per seed before averaging.",
        "policies": {r["policy"]: {k: v for k, v in r.items() if k != "policy"} for r in policy_rows},
        "point_differences": comparisons, "third_check_utility": diagnostic_summary,
        "third_check_interpretation": "Helpful/harmful/neutral compares one candidate's third-score update with the two-view ranking while keeping all other scores fixed. Such isolated AP deltas are not additive; zero isolated benefit does not rule out beneficial joint updates. Labels enter only this post hoc diagnostic, never selection.",
        "runtime": runtime, "retrieval_runtime": retrieval_run,
        "cross_run_original_score_reproducibility": reproducibility,
        "input_hashes": {name: sha256(path) for name, path in paths.items() if path.is_file()},
        "analysis_script_sha256": sha256(Path(__file__)),
        "policy_implementation_sha256": sha256(ROOT / "src/budgeted_cir.py"),
        "arithmetic_validation": "Passed: exact input/candidate coverage; probabilities reproduce raw label logits; score tensor matches journal; all ten call budgets; AP denominator and top-10 label fractions; policy/intent summaries match replay; complete six-wording families.",
        "limitations": ["Two selected development families; no held-out evaluation or population inference.",
                        "Known positives and negatives deliberately included in the 1,500-image gallery; results do not estimate full-gallery performance.",
                        "Semantic selection and rewrite review are AI-assisted unless separately documented; no independent human semantic certification.",
                        "Logical verifier calls exclude rewrite generation; policies are replayed from one physical 720-judgment cache, so per-policy deployment latency was not measured.",
                        "Unjudged gallery images earn no positive AP credit but are reported separately from explicit negatives."]}
    dump(out / "analysis_summary.json", summary)
    csv_rows(out / "policy_metrics.csv", policy_rows)
    csv_rows(out / "per_query_policy_metrics.csv", per_query_rows)
    csv_rows(out / "per_query_seed_metrics.csv", per_seed_rows)
    csv_rows(out / "per_intent_policy_metrics.csv", per_intent_rows)
    csv_rows(out / "third_check_per_query.csv", diagnostic_rows)
    csv_rows(out / "third_check_candidate_diagnostics.csv", candidate_diagnostic_rows)

    lines = ["# Actual frozen-model development pilot", "",
        "Completed inference on **two selected development families, twelve incoming instructions and a 1,500-image restricted, label-enriched gallery**. These point estimates are pipeline diagnostics; they do not estimate full-gallery performance. No population confidence intervals, p-values or significance claims are reported.", "",
        "The gallery contains every annotated candidate for the selected bamboo wind-chime and lavender buzz-cut families plus seeded background images. The actual frozen LinCIR model selected twenty candidates per input; all verification policies receive that same shortlist. Each incoming wording generated its two internal rewrites from its own text alone; the scored panel's construction is documented below.", "",
        "## Measured policy results", "",
        "AP values and fractions below are percentages. Mean AP first averages the six incoming wordings within each family. Worst AP and AP range are calculated within each family before averaging the two families. Random selection averages the prespecified random realizations after those calculations.", "",
        "| Policy | Verifier checks/input | Mean AP@10 | Worst-wording AP@10 | AP range | Explicit negative@10 | Unjudged@10 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in policy_rows:
        lines.append(f"| {r['policy']} | {r['verifier_calls_per_input']} | {100*r['mean_ap10']:.3f} | {100*r['worst_wording_ap10']:.3f} | {100*r['ap10_range']:.3f} | {100*r['explicit_negative_rate10']:.3f} | {100*r['unjudged_rate10']:.3f} |")
    coverage = summaries["retrieval"]
    lines += ["", f"The common shortlist's positive hit@20 is {100*coverage['shortlist_hit20']:.3f}%, positive recall@20 is {100*coverage['shortlist_positive_recall20']:.3f}%, and its mean AP@10 ceiling is {100*coverage['shortlist_ap10_ceiling']:.3f}%. These coverage measures are identical across policies because candidates are held fixed.", "",
        "## Direct utility of a third check", "",
        "Counts below average per incoming instruction. A helpful/harmful/neutral candidate is defined by updating that candidate alone from its two-score mean to its three-score mean, holding the other nineteen candidates fixed. Joint ten-candidate updates can behave differently: isolated AP changes are not additive. Labels are used only for this retrospective diagnostic.", "",
        "| Selector | Helpful selected | Harmful selected | Neutral selected | Inputs with no available helpful check |",
        "|---|---:|---:|---:|---:|"]
    for policy in SELECTORS:
        d = diagnostic_summary[policy]
        lines.append(f"| {policy} | {d['mean_selected_helpful_per_input']:.3f} | {d['mean_selected_harmful_per_input']:.3f} | {d['mean_selected_neutral_per_input']:.3f} | {d['inputs_with_zero_available_helpful_check']}/12 |")
    lines += ["", "Per-input and candidate-level counterfactuals are preserved in `third_check_per_query.csv` and `third_check_candidate_diagnostics.csv`. Single-candidate utility is sparse on this panel. Joint utility requires separate evaluation because combinations can change ordering even when each isolated update is neutral; the zero-isolated-benefit count is not an upper bound on every joint selector.", "",
        "## Actual runtime and reproducibility", "",
        f"Qwen ran on {runtime['gpu_name']} using {runtime['dtype']} precision and {runtime['attention_implementation']} attention. The physical cache contains {runtime['physical_verifier_judgments']} complete candidate/view judgments over {runtime['score_batches']} scoring batches. Summed GPU forward time was {runtime['summed_gpu_forward_seconds']:.3f} seconds ({runtime['judgments_per_gpu_forward_second']:.3f} judgments/forward-second). Scoring wall time excluding the model load was {runtime['scoring_phase_wall_seconds_excluding_model_load']:.3f} seconds ({runtime['judgments_per_scoring_phase_wall_second']:.3f} judgments/wall-second). Peak allocated memory was {runtime['peak_memory_allocated_bytes']/2**30:.3f} GiB.", "",
        f"Producing the 24 rewrites from the source model required {runtime['n_generation_attempts']} model-generation attempts, with retries for {runtime['n_retry_inputs']}/12 inputs. Total generation cost includes rejected attempts: {runtime['rewrite_generated_tokens']} emitted tokens and {runtime['rewrite_generation_gpu_seconds']:.3f} GPU-generation seconds. The most recent generation process took {runtime['rewrite_generation_wall_seconds_including_model_load']:.3f} wall seconds including model load. Verifier prompts contained {runtime['scoring_input_token_min']}–{runtime['scoring_input_token_max']} nonpadding input tokens; exact image-grid sizes and batch statistics are saved in `analysis_summary.json` and the original inference journals.", "",
        "The 50-check policy budgets are logical verifier budgets replayed from the same complete 60-check-per-input cache. They exclude rewrite generation and AI-assisted review effort and do not constitute measured per-policy latency. Model revisions, file hashes, hardware, raw answer-label logits, token IDs and source-only rewrite provenance are preserved. Analysis verified that probabilities reproduce their logits and all ten policy summaries reproduce the cache.", "",
        "The dataset labels remain unchanged. The selected cases and rewrites require independent group review before a final semantic benchmark is claimed. All findings here remain limited to these two development cases and this restricted gallery.", ""]
    mass = runtime["full_vocabulary_true_false_mass"]
    lines[-2:-2] = [
        f"Before binary renormalization, the full-vocabulary mass assigned to True plus False had minimum {mass['min']:.6g}, median {mass['median']:.6g} and mean {mass['mean']:.6g}. It was below 0.1 in {mass['count_below_0_1']}/{mass['judgments']} judgments and below 0.5 in {mass['count_below_0_5']}/{mass['judgments']}. This diagnostic describes the support for the two answer labels in the unconstrained answer distribution; it does not establish relevance calibration.", ""]
    if controlled:
        panel = runtime["rewrite_panel"]
        lines[4:4] = [
            f"**Evidence boundary:** this is a controlled allocation experiment using an AI-assisted reviewed paraphrase panel. Of 24 generated rewrite strings, {panel['reviewed_rewrite_strings_edited']} were corrected across {panel['inputs_with_post_edits']} inputs, with every before/after change and reason preserved. The model-generation source, review ledger and scored panel have separate hashes. Review effort was not timed, and this run does not establish fully automatic end-to-end paraphrase generation or independent human semantic validity.", ""]
    if reproducibility:
        lines[-2:-2] = [
            f"A separate comparison of {reproducibility['shared_original_judgments']} unchanged original-instruction/image pairs across the raw and reviewed runs found {reproducibility['exactly_equal']} exactly equal scores, a maximum absolute difference of {reproducibility['max_absolute_difference']:.6f} and a mean absolute difference of {reproducibility['mean_absolute_difference']:.6f}, in conditional binary score units. The original-only ranking metrics were unchanged. The cause of the numerical differences was not isolated, so raw-versus-reviewed comparisons are descriptive and individual score changes cannot be assigned solely to rewrite corrections. The primary allocation comparisons share identical cached original and first-rewrite scores within one run.", ""]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines))
    print(json.dumps({"status": "complete", "analysis": str(out / "analysis_summary.json"),
                      "families": 2, "inputs": 12, "policies": len(POLICIES),
                      "physical_judgments": runtime["physical_verifier_judgments"],
                      "inferential_statistics_reported": False}, indent=2))


if __name__ == "__main__":
    main()
