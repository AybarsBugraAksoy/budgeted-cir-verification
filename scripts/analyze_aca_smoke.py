#!/usr/bin/env python3
"""Validate and describe the complete real12-query ACA development smoke.

No population interval, held-out confirmation or accuracy-success declaration is
produced. Every selected query remains, including zero-nomination cases.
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
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from anchored_comparative_admission import ACAPlan, CRITERIA, LABELS, ORDERS, apply_evidence
from budgeted_cir import average_precision_at_k
import run_aca_pairwise_pilot as collector


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return collector.rows(path)


def manual_ap(ranking, positives):
    if not positives or len(set(ranking)) != len(ranking):
        raise ValueError("AP needs distinct results and nonempty known-positive denominator")
    count, numerator = 0, 0.
    for rank, candidate in enumerate(ranking[:10], 1):
        if candidate in positives:
            count += 1
            numerator += count / rank
    result = numerator / min(10, len(positives))
    if abs(result - average_precision_at_k(ranking, positives, 10)) > 1e-12:
        raise ValueError("Independent AP calculation disagrees with frozen implementation")
    return result


def metrics(ranking, positives, negatives):
    if positives & negatives:
        raise ValueError("Positive and negative labels overlap")
    return {"ap10": manual_ap(ranking, positives),
            "explicit_negative_rate10": sum(x in negatives for x in ranking[:10]) / 10,
            "unjudged_rate10": sum(x not in positives and x not in negatives for x in ranking[:10]) / 10}


def label(candidate, positives, negatives):
    return "known_positive" if candidate in positives else "explicit_negative" if candidate in negatives else "unjudged"


def csv_write(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def audit(directory):
    protocol_path = directory / "protocol.json"
    digest = sha(protocol_path)
    if protocol_path.with_suffix(".sha256").read_text().split()[0] != digest:
        raise ValueError("ACA protocol sidecar missing or mismatched")
    manifest_path, input_path = directory / "manifest.json", directory / "inputs.jsonl"
    prompt_path = ROOT / "prompts/aca_pairwise_v1.json"
    args = SimpleNamespace(protocol=protocol_path, protocol_sha256=digest,
                           manifest=manifest_path, inputs=input_path, prompt=prompt_path)
    collector.verify_sources(protocol_path, digest, [Path(__file__)])
    protocol, manifest, prompt, inputs, image_records = collector.validate_inputs(args)
    if (manifest["query_count"] != 12 or manifest["family_count"] != 2
            or manifest["expected_judgments"] != 100 or len(inputs) != 100
            or manifest["proposal_count"] != 25):
        raise ValueError("Need exactly the fixed12-input/25-pair/100-prompt smoke")
    output = directory / "comparative_scores.jsonl"
    companion = lambda suffix: output.with_suffix(output.suffix + suffix)
    provenance = json.loads(companion(".provenance.json").read_text())
    config = provenance["configuration"]
    fp = provenance["run_fingerprint"]
    if collector.frozen.fingerprint(config) != fp:
        raise ValueError("Actual inference fingerprint differs from configuration")
    bindings = {"protocol_sha256": digest, "manifest_sha256": sha(manifest_path),
                "inputs_sha256": sha(input_path), "prompt_sha256": sha(prompt_path),
                "script_sha256": sha(Path(collector.__file__)),
                "scorer_sha256": sha(Path(collector.aca_verifier.__file__)),
                "frozen_loader_sha256": sha(Path(collector.frozen.__file__))}
    if any(config.get(k) != value for k, value in bindings.items()):
        raise ValueError("Comparative run source/profile bindings changed")
    baseline = json.loads((ROOT / "results/development_full/shards/shard_0/model_scores.jsonl.provenance.json").read_text())["configuration"]
    for field in ("model_id", "model_path", "model_revision", "dtype", "attention_implementation",
                  "min_pixels", "max_pixels", "seed", "model_files", "packages"):
        if config[field] != baseline[field]:
            raise ValueError(f"Actual initialization profile differs from pinned checkpoint: {field}")
    if config.get("images") != image_records or config.get("new_pointwise_scoring_used") is not False:
        raise ValueError("Comparative input bytes changed or new pointwise scoring was used")
    intended = {collector.key(r): r for r in inputs}
    journal = collector.load_journal(companion(".judgments.jsonl"), fp, intended, prompt["min_label_mass"])
    if set(journal) != set(intended) or len(journal) != 100:
        raise ValueError("No AP output is permitted until all100 actual observations are present")
    cached = rows(output)
    if len(cached) != 100 or len({collector.key(r) for r in cached}) != 100:
        raise ValueError("Incomplete or duplicate comparative cache")
    if any(r != journal.get(collector.key(r)) for r in cached):
        raise ValueError("Comparative cache differs from its complete actual journal")
    vocab = json.loads((Path(config["model_path"]) / "tokenizer.json").read_text())["model"]["vocab"]
    expected_ids = {name: vocab[name] for name in LABELS}
    token_maps = [r["result"]["label_token_ids"] for r in cached]
    if any(token_map != expected_ids for token_map in token_maps):
        raise ValueError("Actual answer-token IDs differ from the pinned tokenizer vocabulary")
    batches = rows(companion(".batches.jsonl"))
    if (any(b["run_fingerprint"] != fp for b in batches)
            or sum(b["batch_size"] for b in batches) != 100
            or sum(b["image_slots"] for b in batches) != 300):
        raise ValueError("Runtime batches do not account for every actual three-image prompt")
    if (sum(b["input_tokens"] for b in batches) != sum(r["result"]["input_tokens"] for r in cached)
            or sum(b["visual_tokens"] for b in batches) != sum(r["result"]["visual_tokens"] for r in cached)):
        raise ValueError("Actual token totals disagree between judgments and runtime batches")
    for record in cached:
        result = record["result"]
        if (sum(result["visual_tokens_per_image"]) != result["visual_tokens"]
                or len(result["visual_tokens_per_image"]) != 3):
            raise ValueError("Comparative visual tokens are not aligned with all three images")
        merge = result["spatial_merge_size"]
        if (not isinstance(merge, int) or merge < 1
                or [math.prod(grid) // (merge * merge) for grid in result["image_grid_thw"]]
                   != result["visual_tokens_per_image"]):
            raise ValueError("Recorded visual tokens do not derive from actual image grids")
    failures = companion(".failures.jsonl")
    if failures.exists() and failures.read_text().strip():
        raise ValueError("Failed inference attempts require an explicit additional cost audit")
    summary = json.loads(companion(".summary.json").read_text())
    if (summary.get("event") != "complete" or summary.get("run_fingerprint") != fp
            or summary.get("selected_queries") != 12 or summary.get("successful_comparisons") != 100
            or summary.get("expected_comparisons") != 100 or summary.get("actual_new_image_slots") != 300
            or summary.get("logical_reused_pointwise_judgments") != 360
            or summary.get("confirmatory_AP_claim") is not False):
        raise ValueError("Summary does not establish complete real smoke collection")
    return manifest, config, cached, batches, summary, provenance, bindings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/aca_smoke")
    parser.add_argument("--report", type=Path, default=ROOT / "research/aca_pilot_results.md")
    args = parser.parse_args()
    directory = args.directory.resolve()
    manifest, config, cached, batches, runtime_summary, provenance, bindings = audit(directory)
    public = collector.keyed(rows(ROOT / "results/breadth_development/coverage/top100_manifest.jsonl"))
    by_pair = defaultdict(list)
    for row in cached:
        by_pair[row["pair_id"]].append({"criterion": row["criterion"], "order": row["order"],
                                       "label_logits": row["result"]["label_logits"],
                                       "label_mass": row["result"]["label_mass"]})
    metrics_rows, decisions, query_results, grouped = [], [], [], defaultdict(lambda: defaultdict(list))
    reason_counts, deltas, raw_outcomes = Counter(), [], Counter()
    criterion_order_consistent = 0
    for source in manifest["queries"]:
        plan = ACAPlan.from_mapping(source)
        original = public[plan.query_id]
        for field in ("intent_id", "reference_group", "reference_signature", "reference_image", "instruction"):
            if source[field] != original[field]:
                raise ValueError(f"Selected query metadata changed, including a zero-nomination case: {field}")
        if set(source["positives"]) != set(original["positives"]) or set(source["negatives"]) != set(original["negatives"]):
            raise ValueError("Smoke evaluation changed original public relevance denominators")
        evidence = {n.pair_id: {"pair_id": n.pair_id, "query_id": n.query_id,
                               "challenger_id": n.challenger_id, "incumbent_id": n.incumbent_id,
                               "observations": by_pair[n.pair_id]} for n in plan.nominations}
        result = apply_evidence(plan, evidence)
        if not result["evidence_complete"]:
            raise ValueError("Incomplete comparative evidence cannot become an empirical policy result")
        positive, negative = set(source["positives"]), set(source["negatives"])
        original30 = [plan.candidate_ids[i] for i in sorted(range(30), key=lambda i: (-plan.original_scores[i], i))]
        rankings = {"original20": list(plan.baseline_ranking[:20]),
                    "original30": original30, "aca": result["ranking"]}
        local = {}
        for policy, ranking in rankings.items():
            value = metrics(ranking, positive, negative)
            local[policy] = value
            grouped[policy][source["intent_id"]].append(value)
            metrics_rows.append({"query_id": plan.query_id, "intent_id": source["intent_id"],
                                 "reference_group": source["reference_group"], "policy": policy, **value})
        delta = local["aca"]["ap10"] - local["original20"]["ap10"]
        deltas.append(delta)
        for decision, nomination in zip(result["decisions"], plan.nominations):
            reason_counts[decision["reason"]] += 1
            isolated = list(plan.baseline_ranking)
            i, j = nomination.incumbent_slot - 1, nomination.challenger_tail_position - 1
            isolated[i], isolated[j] = isolated[j], isolated[i]
            isolated_delta = manual_ap(isolated, positive) - local["original20"]["ap10"]
            decisions.append({**decision,
                              "challenger_public_label": label(nomination.challenger_id, positive, negative),
                              "incumbent_public_label": label(nomination.incumbent_id, positive, negative),
                              "isolated_known_ap10_delta_if_swapped": isolated_delta})
            observations = {(x["criterion"], x["order"]): x for x in evidence[nomination.pair_id]["observations"]}
            from anchored_comparative_admission import RelativeObservation
            for criterion in CRITERIA:
                outcomes = [RelativeObservation.from_mapping(observations[criterion, order]).canonical_outcome for order in ORDERS]
                criterion_order_consistent += int(outcomes[0] == outcomes[1])
                raw_outcomes.update(outcomes)
            raw = [r for r in cached if r["pair_id"] == nomination.pair_id]
            if decision["accepted"] and any(not r["result"]["format_guard_passed"] for r in raw):
                raise ValueError("An admission bypassed an actual answer-format failure")
        query_results.append({"query_id": plan.query_id, "intent_id": source["intent_id"],
                              "proposal_count": len(plan.nominations), "aca_minus_original20_ap10": delta,
                              **result})
    if len(query_results) != 12 or sum(r["relative_prompts_observed"] for r in query_results) != 100:
        raise ValueError("A selected query or actual prompt was omitted")
    if sum(r["pointwise_judgments"] for r in query_results) != 360:
        raise ValueError("Logical cached pointwise cost changed")
    summaries = {}
    family_rows = []
    for policy, families in grouped.items():
        if len(families) != 2 or any(len(values) != 6 for values in families.values()):
            raise ValueError("Smoke results must retain two complete six-wording families")
        per_family = []
        for family, values in families.items():
            row = {"policy": policy, "intent_id": family,
                   "mean_ap10": statistics.mean(v["ap10"] for v in values),
                   "worst_wording_ap10": min(v["ap10"] for v in values),
                   "explicit_negative_rate10": statistics.mean(v["explicit_negative_rate10"] for v in values),
                   "unjudged_rate10": statistics.mean(v["unjudged_rate10"] for v in values)}
            per_family.append(row); family_rows.append(row)
        summaries[policy] = {key: statistics.mean(row[key] for row in per_family)
                             for key in ["mean_ap10", "worst_wording_ap10", "explicit_negative_rate10", "unjudged_rate10"]}
    masses = [r["result"]["label_mass"] for r in cached]
    accepted = [d for d in decisions if d["accepted"]]
    result = {
        "study": "ACTUAL_FROZEN_ACA_DEVELOPMENT_EXECUTION_SMOKE",
        "execution_integrity_passed": True, "population_accuracy_success_declared": False,
        "query_count": 12, "families": 2, "zero_nomination_inputs": sum(r["proposal_count"] == 0 for r in query_results),
        "actual_new_comparative_prompts": 100, "actual_new_image_slots": 300,
        "actual_unique_nomination_pairs": 25, "cached_real_pointwise_scores_reused": 360,
        "logical_ranking_prompts_whole_panel": 460, "logical_image_slots_whole_panel": 1020,
        "max_per_query_ranking_prompts": 42, "max_per_query_image_slots": 96,
        "summaries": summaries, "admission_reason_counts": dict(reason_counts),
        "accepted_replacements": len(accepted),
        "known_ap_inputs_helped": sum(x > 0 for x in deltas),
        "known_ap_inputs_harmed": sum(x < 0 for x in deltas),
        "known_ap_inputs_unchanged": sum(x == 0 for x in deltas),
        "accepted_isolated_known_ap_helpful": sum(d["isolated_known_ap10_delta_if_swapped"] > 0 for d in accepted),
        "accepted_isolated_known_ap_harmful": sum(d["isolated_known_ap10_delta_if_swapped"] < 0 for d in accepted),
        "accepted_isolated_known_ap_neutral": sum(d["isolated_known_ap10_delta_if_swapped"] == 0 for d in accepted),
        "criterion_order_agreement": {"consistent": criterion_order_consistent, "total": 50},
        "raw_canonical_criterion_outcome_counts": dict(raw_outcomes),
        "raw_argmax_label_counts": dict(Counter(r["result"]["label"] for r in cached)),
        "answer_label_mass": {"min": min(masses), "mean": statistics.mean(masses), "max": max(masses),
                              "format_guard_failures": sum(not r["result"]["format_guard_passed"] for r in cached)},
        "actual_label_token_ids": cached[0]["result"]["label_token_ids"],
        "actual_comparative_runtime": {
            "gpu_forward_seconds": sum(b["gpu_forward_seconds"] for b in batches),
            "preprocessing_seconds": sum(b["preprocessing_seconds"] for b in batches),
            "recorded_input_tokens": sum(b["input_tokens"] for b in batches),
            "recorded_visual_tokens": sum(b["visual_tokens"] for b in batches),
            "peak_memory_allocated_bytes": max(b["peak_memory_allocated_bytes"] for b in batches),
            "final_process_wall_seconds": runtime_summary.get("wall_seconds"),
            "resumed_before_final_process": runtime_summary.get("resumed_before_this_process", False),
            "scope": "Comparative collection only; cached original30 stage and full deployment latency are not measured here"},
        "protocol_sha256": bindings["protocol_sha256"],
        "comparative_cache_sha256": sha(directory / "comparative_scores.jsonl"),
        "comparative_journal_sha256": sha(directory / "comparative_scores.jsonl.judgments.jsonl"),
        "analysis_script_sha256": sha(Path(__file__)), "slurm_job_id": provenance.get("slurm_job_id"),
        "scope": "Tiny hash-selected DEVELOPMENT smoke; no unseen query validation, population interval, formal safety/calibration or accuracy-success claim. AP uses incomplete public positives; unjudged images are not proven negatives. Isolated replacement utilities are retrospective and nonadditive. Structural controller invariants are not AP guarantees.",
    }
    csv_write(directory / "per_query_policy_metrics.csv", metrics_rows)
    csv_write(directory / "per_family_policy_metrics.csv", family_rows)
    csv_write(directory / "nomination_decisions.csv", decisions)
    (directory / "controller_results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in query_results))
    (directory / "analysis_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    report = ["# Actual ACA development smoke results", "", "**Execution diagnostic only: 12 inputs from two complete development families. No population accuracy or robustness success is declared.**", "", "The frozen fixed-slot ACA architecture reused 360 actual original-wording scores, evaluated 25 nominated challenger/incumbent pairs in both criteria and both image orders, and collected 100 real three-image comparative prompts. Both zero-nomination queries remain in every denominator.", "", "| Method | Mean AP@10 | Worst-wording AP@10 | Explicit negatives@10 | Unjudged@10 |", "|---|---:|---:|---:|---:|"]
    for policy, s in summaries.items():
        report.append("| " + policy + " | " + " | ".join(f"{100*s[k]:.3f}%" for k in ["mean_ap10", "worst_wording_ap10", "explicit_negative_rate10", "unjudged_rate10"]) + " |")
    report += ["", f"ACA accepted **{len(accepted)}** replacements. Known-positive AP improved on {result['known_ap_inputs_helped']} inputs, decreased on {result['known_ap_inputs_harmed']}, and was unchanged on {result['known_ap_inputs_unchanged']}. These are descriptive smoke observations, not held-out effects or proof of per-query safety.", "", "Admission reasons: " + ", ".join(f"{name}: {count}" for name, count in reason_counts.items()) + ".", "", f"Canonical criterion preferences agreed across both physical orders on {criterion_order_consistent}/50 factor pairs. The full-vocabulary five-label support has mean {statistics.mean(masses):.6f}, minimum {min(masses):.6f}; {result['answer_label_mass']['format_guard_failures']} actual format guards failed. Format support is not relevance calibration.", "", "The controller preserves the top3 prefix and every retained original anchor position. An accepted challenger swaps with exactly the incumbent shown to the model. The displaced incumbent moves to its challenger's old tail position. Neither those structural facts nor agreement across orders guarantees AP or semantic correctness.", "", "## Cost and trace validation", "", "Physical new collection: 100 comparative prompts with 300 image positions. Logical full-method accounting includes 360 cached pointwise judgments, giving 460 ranking prompts and 1,020 image positions across all 12 inputs. The per-input cap is 42 ranking prompts and 96 image positions; actual proposals vary. These are not FLOP or latency equivalences to the old pointwise budget.", "", f"The new comparative collector recorded {result['actual_comparative_runtime']['gpu_forward_seconds']:.3f} summed synchronized GPU-forward seconds and {result['actual_comparative_runtime']['preprocessing_seconds']:.3f} preprocessing seconds, with {result['actual_comparative_runtime']['recorded_input_tokens']:,} input tokens and {result['actual_comparative_runtime']['recorded_visual_tokens']:,} visual tokens. This measures comparative collection only; the reused pointwise stage and end-to-end deployment latency are not measured.", "", "Every planned key, complete journal/cache row, actual five-label logits/logprobs/normalizer/token mapping, A/B image identity, original instruction, image hash, profile and batch/token total passed validation. AP was independently reconstructed and checked against the frozen implementation. No missing comparative observation was replaced by an invented score.", "", "## Interpretation boundary", "", "The labels are incomplete public annotations. Unjudged candidates must not be treated as certified negatives. Individual known-AP utilities of possible slot replacements are retrospective diagnostics and are not generally additive. No thresholds were selected using the 96 supplemental inputs or 129 observed held-out families.", "", "This smoke can establish collection feasibility and audit behavior. A revised architecture or prompt requires development work and a separately reserved evaluation cohort; no small smoke gain should be reported as generalization. Original20 remains the practical baseline pending such evidence.", "", "Evidence: [analysis summary](../results/aca_smoke/analysis_summary.json), [nomination decisions](../results/aca_smoke/nomination_decisions.csv), [per-query metrics](../results/aca_smoke/per_query_policy_metrics.csv), [controller traces](../results/aca_smoke/controller_results.jsonl).", ""]
    args.report.write_text("\n".join(report))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
