#!/usr/bin/env python3
"""Merge all protocol-frozen HELD-OUT score shards after global text-review closure."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from budgeted_cir import CachedQuery, validate_cache
from prepare_development_shards import json_bytes, jsonl_bytes, read_rows, sha256, unique_by_id
from summarize_verifier_run import summarize as summarize_runtime
from heldout_contracts import (load_protocol, validate_panel, preserve_full_inputs,
                               require_runtime_profile)
from curate_heldout_rewrites import verify_closed


IMMUTABLE_FIELDS = ("query_id", "intent_id", "reference_group", "component_id",
                    "reference_signature", "instruction", "candidate_ids", "candidate_images",
                    "reference_image", "positives", "negatives", "split", "restricted_gallery", "gallery_size")
SCORE_PROFILE_FIELDS = ("model_id", "model_revision", "model_path", "system_prompt", "dtype",
                        "attention_implementation", "min_pixels", "max_pixels", "seed", "batch_size",
                        "script_sha256", "model_files", "packages")
GENERATION_PROFILE_FIELDS = ("model_id", "model_revision", "system_prompt", "rewrite_system_sha256",
                             "max_new_tokens", "enforce_anchor_gate", "dtype", "attention_implementation",
                             "seed", "script_sha256", "packages")


def profile(configuration: dict, keys: tuple[str, ...]) -> dict:
    if any(key not in configuration for key in keys):
        raise ValueError("Run provenance lacks a required comparable model/prompt/inference setting")
    return {key: configuration[key] for key in keys}


def merge_shards(plan_path: Path, output: Path, protocol_path: Path = ROOT/"results/heldout_full/protocol.json") -> dict:
    protocol, binding = load_protocol(protocol_path)
    plan = json.loads(plan_path.read_text())
    validate_panel(plan, protocol, binding)
    closure = verify_closed(protocol_path, plan_path)
    expected_count, shard_count = protocol["expected_inputs"], protocol["shard_count"]
    source = plan["source"]
    if sha256(Path(source["retrieval_manifest"])) != source["retrieval_manifest_sha256"]:
        raise ValueError("Full retrieval manifest changed after sharding")
    if sha256(Path(source["expected_queries"])) != source["expected_queries_sha256"]:
        raise ValueError("Held-out query panel changed after sharding")
    for path_key, hash_key in (("strict_manifest", "strict_manifest_sha256"),
                               ("retrieval_provenance", "retrieval_provenance_sha256")):
        if sha256(Path(source[path_key])) != source[hash_key]:
            raise ValueError("Split audit or full-retrieval provenance changed after sharding")
    source_rows = unique_by_id(read_rows(Path(source["retrieval_manifest"])))
    if set(source_rows) != set(plan["query_ids"]) or len(source_rows) != expected_count:
        raise ValueError("Plan and original full retrieval coverage differ")
    strict_rows = unique_by_id(read_rows(Path(source["strict_manifest"])), "normalized_query_id")
    heldout_ids = {qid for qid, row in strict_rows.items() if row.get("eligible") is True and row.get("split") == "heldout"}
    if set(source_rows) != heldout_ids:
        raise ValueError("Merged held-out panel must cover every eligible held-out input and no development input")
    dev_groups = {row["component_id"] for row in strict_rows.values()
                  if row.get("eligible") is True and row.get("split") == "development"}
    all_inputs, all_scores, shard_records = {}, {}, []
    reference_owner, common_score, common_generation, common_runtime = {}, None, None, None
    for entry in sorted(plan["shards"], key=lambda row: row["shard_id"]):
        paths = {name: Path(entry[name]) for name in
                 ("inputs", "generated_rewrites", "reviewed_rewrites", "rewrite_review", "model_scores")}
        if any(not path.is_file() for path in paths.values()):
            raise ValueError(f"Shard {entry['shard_id']} is missing an input/generation/review/score artifact")
        if entry["input_count"] != len(entry["query_ids"]) or sha256(paths["inputs"]) != entry["inputs_sha256"]:
            raise ValueError("Shard input count or frozen input hash changed")
        inputs = unique_by_id(read_rows(paths["inputs"]))
        generated = unique_by_id(read_rows(paths["generated_rewrites"]))
        reviewed = unique_by_id(read_rows(paths["reviewed_rewrites"]))
        if set(inputs) != set(entry["query_ids"]) or len(inputs) != entry["input_count"]:
            raise ValueError("Shard query coverage differs from the frozen plan")
        preserve_full_inputs(inputs, generated, "Generated rewrites")
        preserve_full_inputs(inputs, reviewed, "Reviewed rewrites")
        for query_id, row in inputs.items():
            if query_id in all_inputs:
                raise ValueError("Query ID appears in more than one shard")
            if (row.get("split") != "heldout" or row.get("restricted_gallery") is not False
                    or row.get("gallery_size") != plan["gallery_size"]
                    or row.get("evaluation_protocol") != binding):
                raise ValueError("A score shard changed held-out membership or full-gallery scope")
            for field in IMMUTABLE_FIELDS:
                if field != "component_id" and row.get(field) != source_rows[query_id].get(field):
                    raise ValueError("Shard inputs differ from their original frozen full-retrieval record")
            group = row["reference_group"]
            if group in dev_groups:
                raise ValueError("A frozen development reference component leaked into held-out scores")
            if group in reference_owner and reference_owner[group] != entry["shard_id"]:
                raise ValueError("A reference group was split across score shards")
            reference_owner[group] = entry["shard_id"]
            all_inputs[query_id] = row
        review = json.loads(paths["rewrite_review"].read_text())
        generated_hash, reviewed_hash = sha256(paths["generated_rewrites"]), sha256(paths["reviewed_rewrites"])
        if (review.get("passed_for_diagnostic_scoring") is not True
                or review.get("source_generation_sha256") != generated_hash
                or review.get("source_sha256") != reviewed_hash
                or review.get("inputs_reviewed") != len(inputs)
                or review.get("rewrites_reviewed") != 2*len(inputs)):
            raise ValueError("Review approval/counts do not bind the exact generated and scored rewrite files")
        reviews = unique_by_id(review.get("reviews", []))
        if set(reviews) != set(inputs):
            raise ValueError("Review record is missing an intended input")
        generation_provenance_path = paths["generated_rewrites"].with_suffix(".jsonl.provenance.json")
        generation_journal_path = paths["generated_rewrites"].with_suffix(".jsonl.judgments.jsonl")
        generation_provenance = json.loads(generation_provenance_path.read_text())
        generation_config = generation_provenance["configuration"]
        if (generation_config.get("input_sha256") != sha256(paths["inputs"])
                or generation_config.get("mode") != "generate_rewrites"):
            raise ValueError("Generation provenance does not bind this shard's exact original inputs")
        generator_profile = profile(generation_config, GENERATION_PROFILE_FIELDS)
        raw_generation = unique_by_id(read_rows(generation_journal_path))
        if set(raw_generation) != set(inputs):
            raise ValueError("Generated rewrite journal does not contain every intended original input")
        for query_id, row in reviewed.items():
            instruction_hash = hashlib.sha256(row["instruction"].encode()).hexdigest()
            for variant in (row, generated[query_id]):
                rp = variant.get("rewrite_provenance", {})
                if (rp.get("source_query_id") != query_id or rp.get("source_instruction_sha256") != instruction_hash
                        or rp.get("benchmark_paraphrases_used") is not False
                        or rp.get("image_input_used") is not False
                        or rp.get("generator_id") != generator_profile["model_id"]
                        or rp.get("generator_revision") != generator_profile["model_revision"]
                        or rp.get("generator_run_fingerprint") != generation_provenance["run_fingerprint"]
                        or rp.get("prompt_sha256") != generator_profile["rewrite_system_sha256"]):
                    raise ValueError("A rewrite's input-only source/model/prompt lineage is inconsistent")
            raw = raw_generation[query_id]
            if (raw.get("run_fingerprint") != generation_provenance["run_fingerprint"]
                    or raw.get("rewrites") != generated[query_id].get("rewrites")
                    or hashlib.sha256(raw["raw_response"].encode()).hexdigest() != generated[query_id]["rewrite_provenance"]["raw_response_sha256"]):
                raise ValueError("Generated texts do not match the actual frozen-model raw response journal")
            reviewed_texts = row.get("rewrites")
            if (not isinstance(reviewed_texts, list) or len(reviewed_texts) != 2
                    or any(not isinstance(text, str) or not text.strip() for text in reviewed_texts)):
                raise ValueError("Reviewed inputs lack two valid rewrite strings")
            post_edit = row["rewrite_provenance"].get("post_edit", {})
            if (post_edit.get("source_file_sha256") != generated_hash
                    or post_edit.get("source_model_rewrites") != generated[query_id]["rewrites"]
                    or post_edit.get("source_instruction_sha256") != instruction_hash
                    or post_edit.get("benchmark_wordings_substituted") is not False
                    or post_edit.get("candidate_labels_changed") is not False):
                raise ValueError("Post-edit lineage is missing or does not bind this exact model-generated source")
            if (reviews[query_id].get("passed_for_controlled_diagnostic") is not True
                    or reviews[query_id].get("instruction") != row["instruction"]
                    or reviews[query_id].get("source_model_rewrites") != generated[query_id]["rewrites"]
                    or reviews[query_id].get("scored_rewrites") != reviewed_texts):
                raise ValueError("Per-input review does not approve the exact scored rewrite strings")
        cache_rows = unique_by_id(read_rows(paths["model_scores"]))
        score_provenance_path = paths["model_scores"].with_suffix(".jsonl.provenance.json")
        score_provenance = json.loads(score_provenance_path.read_text())
        score_config = score_provenance["configuration"]
        if score_config.get("mode") != "score" or score_config.get("input_sha256") != reviewed_hash:
            raise ValueError("Actual scoring provenance does not bind the exact approved reviewed input file")
        score_profile = profile(score_config, SCORE_PROFILE_FIELDS)
        if (generator_profile != protocol["common_generation_profile"]
                or score_profile != protocol["common_score_profile"]):
            raise ValueError("Held-out generation or scoring differs from the pre-frozen development method")
        if (score_profile["model_id"] != generator_profile["model_id"]
                or score_profile["model_revision"] != generator_profile["model_revision"]):
            raise ValueError("Rewrite generation and verification used different pinned checkpoints")
        runtime_profile = require_runtime_profile(score_provenance["runtime"], protocol)
        if common_score is None:
            common_score, common_generation, common_runtime = score_profile, generator_profile, runtime_profile
        elif (score_profile != common_score or generator_profile != common_generation or runtime_profile != common_runtime):
            raise ValueError("Shards use incompatible checkpoint/prompt/pixel/precision/seed/batch/runtime profiles")
        runtime = summarize_runtime(paths["reviewed_rewrites"], paths["model_scores"],
                                    "protocol_frozen_controlled_AI_reviewed_HELDOUT_allocation_evaluation")
        if (runtime["input_count"] != entry["input_count"]
                or runtime["successful_unique_judgments"] != entry["expected_judgments"]
                or runtime["expected_judgments"] != entry["input_count"]*60):
            raise ValueError("A score shard lacks the exact expected complete 60-judgment inputs")
        if set(cache_rows) != set(inputs):
            raise ValueError("Score cache query coverage differs from the intended shard")
        for query_id, row in cache_rows.items():
            original = inputs[query_id]
            if row.get("run_fingerprint") != score_provenance["run_fingerprint"]:
                raise ValueError("A replay-cache row names a different scoring run")
            for key in ("intent_id", "reference_group", "candidate_ids", "positives", "negatives"):
                if row[key] != original[key]:
                    raise ValueError("Scored cache changed candidate order, grouping, or public labels")
            row = dict(row, component_id=original["reference_group"], source_shard=entry["shard_id"])
            all_scores[query_id] = row
        tracked = {name: {"path": str(path.resolve()), "sha256": sha256(path)} for name, path in paths.items()}
        tracked.update({"generation_provenance": {"path": str(generation_provenance_path.resolve()), "sha256": sha256(generation_provenance_path)},
                        "generation_journal": {"path": str(generation_journal_path.resolve()), "sha256": sha256(generation_journal_path)},
                        "score_provenance": {"path": str(score_provenance_path.resolve()), "sha256": sha256(score_provenance_path)}})
        shard_records.append({"shard_id": entry["shard_id"], "sources": tracked, "runtime_sanity": runtime,
                              "reviewer": review.get("reviewer"), "review_scope": review.get("scope"),
                              "generation_run_fingerprint": generation_provenance["run_fingerprint"],
                              "score_run_fingerprint": score_provenance["run_fingerprint"]})
    if set(all_scores) != set(plan["query_ids"]) or len(all_scores) != expected_count:
        raise ValueError("Merged score panel is incomplete or includes unintended queries")
    merged = [all_scores[query_id] for query_id in sorted(all_scores)]
    validate_cache([CachedQuery.from_mapping(row) for row in merged])
    content = jsonl_bytes(merged)
    actual_judgments = sum(row["runtime_sanity"]["successful_unique_judgments"] for row in shard_records)
    if actual_judgments != expected_count*60:
        raise ValueError("Merged actual judgment count is inconsistent with the full intended panel")
    if len({row["intent_id"] for row in merged}) != protocol["expected_intents"] or len(reference_owner) != protocol["expected_reference_components"]:
        raise ValueError("Merged held-out family or reference-component count differs from the frozen protocol")
    closure_path = Path(plan["review_closure"])
    provenance = {"scope": "Protocol-frozen controlled AI-reviewed HELD-OUT allocation evaluation; not fully automatic end-to-end retrieval",
                  "protocol": binding, "split": "heldout", "development_inputs_used": False,
                  "review_closure": {"path": str(closure_path.resolve()), "sha256": sha256(closure_path)},
                  "analysis_plan": closure["analysis_plan"], "all_reviews_closed_before_scoring": True,
                  "heldout_inputs_used": True, "full_release_index_scope": True,
                  "input_count": expected_count, "intent_count": len({row["intent_id"] for row in merged}),
                  "reference_groups": len(reference_owner), "shard_count": shard_count,
                  "query_ids": sorted(all_scores), "expected_judgment_count": expected_count*60,
                  "actual_judgment_count": actual_judgments, "merged_cache_sha256": hashlib.sha256(content).hexdigest(),
                  "shard_plan": str(plan_path.resolve()), "shard_plan_sha256": sha256(plan_path),
                  "source_retrieval": source, "common_score_profile": common_score,
                  "common_generation_profile": common_generation, "common_runtime_profile": common_runtime,
                  "aggregate_gpu_forward_seconds": sum(row["runtime_sanity"]["gpu_forward_seconds"] for row in shard_records),
                  "aggregate_preprocessing_seconds": sum(row["runtime_sanity"]["preprocessing_seconds"] for row in shard_records),
                  "aggregate_driver_wall_seconds": sum(row["runtime_sanity"]["driver_wall_seconds"] for row in shard_records),
                  "shards": shard_records}
    files = {output: content, output.with_suffix(output.suffix+".provenance.json"): json_bytes(provenance)}
    for path, data in files.items():
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite incompatible merged artifact: {path}")
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(data)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT/"results/heldout_full/shards/shards.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/heldout_full/model_scores.jsonl")
    parser.add_argument("--protocol", type=Path, default=ROOT/"results/heldout_full/protocol.json")
    args = parser.parse_args()
    result = merge_shards(args.plan, args.output, args.protocol)
    print(json.dumps({key: result[key] for key in ("input_count", "intent_count", "reference_groups",
                      "actual_judgment_count", "merged_cache_sha256", "aggregate_gpu_forward_seconds")}, indent=2))


if __name__ == "__main__":
    main()
