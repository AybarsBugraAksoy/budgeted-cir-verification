"""Read-only contracts shared by the separate, protocol-bound held-out tools."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from prepare_development_shards import ROOT, json_bytes, jsonl_bytes, read_rows, sha256, unique_by_id
from merge_development_scores import (GENERATION_PROFILE_FIELDS, SCORE_PROFILE_FIELDS,
                                      preserve_inputs, profile)

RUNTIME_PROFILE_FIELDS = ("torch", "transformers", "cuda", "cudnn", "gpu_name")


def require_runtime_profile(runtime: dict, protocol: dict) -> dict:
    if any(key not in runtime for key in RUNTIME_PROFILE_FIELDS):
        raise ValueError("Run provenance lacks a required frozen runtime setting")
    actual = {key: runtime[key] for key in RUNTIME_PROFILE_FIELDS}
    if actual != protocol.get("common_runtime_profile"):
        raise ValueError("Held-out runtime differs from the frozen development runtime")
    return actual


def load_protocol(path: Path) -> tuple[dict, dict]:
    path = path.resolve()
    protocol_hash = sha256(path)
    sidecar = path.with_suffix(".sha256")
    if not sidecar.is_file() or not sidecar.read_text().split() or sidecar.read_text().split()[0] != protocol_hash:
        raise ValueError("Held-out protocol differs from its frozen protocol.sha256 sidecar")
    protocol = json.loads(path.read_text())
    required = ("expected_inputs", "expected_intents", "expected_reference_components", "shard_count", "seed")
    if protocol.get("split") != "heldout" or any(
            isinstance(protocol.get(key), bool) or not isinstance(protocol.get(key), int) for key in required):
        raise ValueError("A frozen held-out protocol with explicit integer panel/shard counts is required")
    if (protocol["expected_inputs"] != 6*protocol["expected_intents"]
            or not 0 < protocol["shard_count"] <= protocol["expected_reference_components"] <= protocol["expected_intents"]):
        raise ValueError("Protocol counts do not describe complete six-wording reference-component groups")
    for key in ("strict_manifest_sha256", "expected_queries_sha256", "release_index_sha256"):
        if not isinstance(protocol.get(key), str) or len(protocol[key]) != 64:
            raise ValueError("Protocol must freeze strict manifest, query-panel, and gallery-index hashes")
    reference = protocol.get("development_merge_provenance", {})
    devpath = Path(reference.get("path", ""))
    if not devpath.is_absolute() or not devpath.is_file() or sha256(devpath) != reference.get("sha256"):
        raise ValueError("Frozen development reference provenance is missing or changed")
    development = json.loads(devpath.read_text())
    if (protocol.get("common_score_profile") != development.get("common_score_profile")
            or protocol.get("common_generation_profile") != development.get("common_generation_profile")
            or protocol.get("common_runtime_profile") != development.get("common_runtime_profile")):
        raise ValueError("Held-out model, prompt, and inference profiles must exactly match the frozen development profiles")
    require_runtime_profile(development.get("common_runtime_profile", {}), protocol)
    profile(protocol["common_score_profile"], SCORE_PROFILE_FIELDS)
    profile(protocol["common_generation_profile"], GENERATION_PROFILE_FIELDS)
    files = protocol.get("frozen_files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Protocol must freeze the implementation and review-rubric files")
    for relative, expected_hash in files.items():
        candidate = Path(relative)
        target = (ROOT/candidate).resolve()
        if candidate.is_absolute() or not target.is_relative_to(ROOT) or not target.is_file() or sha256(target) != expected_hash:
            raise ValueError(f"Frozen implementation file is missing or changed: {relative}")
    rubric = protocol.get("review_rubric", {})
    rubric_path = Path(rubric.get("path", ""))
    if not rubric_path.is_absolute() or not rubric_path.is_file() or sha256(rubric_path) != rubric.get("sha256"):
        raise ValueError("Frozen source-only review rubric is missing or changed")
    hypothesis = protocol.get("primary_hypothesis", {})
    if (hypothesis.get("controls") != ["random", "entropy", "head_margin"]
            or hypothesis.get("metric") != "worst_wording_ap10"
            or hypothesis.get("all_lower_bounds_strictly_positive") is not True
            or hypothesis.get("mean_noninferiority_control") != "entropy"
            or hypothesis.get("mean_noninferiority_margin") != -.01
            or protocol.get("bootstrap_replicates") != 2000 or protocol.get("random_seeds") != 10):
        raise ValueError("Protocol does not freeze the specified primary hypothesis and inference settings")
    if sha256(path) != protocol_hash:
        raise ValueError("Held-out protocol changed during validation")
    return protocol, {"path": str(path), "sha256": protocol_hash}


def require_protocol_binding(plan: dict, binding: dict) -> None:
    if plan.get("protocol") != binding:
        raise ValueError("Shard plan is not bound to this exact frozen protocol")


def preserve_full_inputs(inputs: dict, other: dict, name: str) -> None:
    preserve_inputs(inputs, other, name)
    for query_id, source in inputs.items():
        for key, value in source.items():
            if key not in ("rewrites", "rewrite_provenance") and other[query_id].get(key) != value:
                raise ValueError(f"{name} changed frozen metadata {key} for {query_id}")


def validate_panel(plan: dict, protocol: dict, binding: dict) -> None:
    require_protocol_binding(plan, binding)
    if (plan.get("split") != "heldout" or plan.get("heldout_inputs_used") is not True
            or plan.get("development_inputs_used") is not False or plan.get("full_release_index_scope") is not True
            or plan.get("input_count") != protocol["expected_inputs"]
            or plan.get("intent_count") != protocol["expected_intents"]
            or plan.get("reference_groups") != protocol["expected_reference_components"]
            or plan.get("shard_count") != protocol["shard_count"]
            or len(plan.get("shards", [])) != protocol["shard_count"]):
        raise ValueError("Shard plan does not describe the complete frozen held-out panel")
    if sorted(entry["shard_id"] for entry in plan["shards"]) != list(range(protocol["shard_count"])):
        raise ValueError("Shard identities are duplicated or incomplete")
    flat = [qid for entry in plan["shards"] for qid in entry["query_ids"]]
    if len(flat) != len(set(flat)) or sorted(flat) != sorted(plan["query_ids"]) or len(flat) != protocol["expected_inputs"]:
        raise ValueError("Shard query lists do not cover every held-out input exactly once")
    if any(entry["input_count"] != len(entry["query_ids"]) or entry["input_count"] % 6
           or entry["expected_judgments"] != entry["input_count"]*60 for entry in plan["shards"]):
        raise ValueError("A variable-size shard does not preserve complete six-wording inputs or its judgment budget")


def review_source_paths(entry: dict) -> dict[str, Path]:
    return {key: Path(entry[key]) for key in ("inputs", "generated_rewrites", "reviewed_rewrites", "rewrite_review", "model_scores")}


def verify_review(entry: dict, binding: dict) -> dict:
    """Validate only text/provenance contracts; this is not a semantic oracle."""
    paths = review_source_paths(entry)
    original = unique_by_id(read_rows(paths["inputs"]))
    generated = unique_by_id(read_rows(paths["generated_rewrites"]))
    reviewed = unique_by_id(read_rows(paths["reviewed_rewrites"]))
    preserve_full_inputs(original, generated, "Held-out model generation")
    preserve_full_inputs(original, reviewed, "Held-out reviewed panel")
    if len(original) != entry["input_count"] or set(original) != set(entry["query_ids"]):
        raise ValueError("Review does not cover this complete planned held-out shard")
    ledger = json.loads(paths["rewrite_review"].read_text())
    if (ledger.get("protocol") != binding or ledger.get("split") != "heldout"
            or ledger.get("passed_for_diagnostic_scoring") is not True
            or ledger.get("source_generation_sha256") != sha256(paths["generated_rewrites"])
            or ledger.get("source_sha256") != sha256(paths["reviewed_rewrites"])
            or ledger.get("inputs_reviewed") != len(original)
            or ledger.get("rewrites_reviewed") != 2*len(original)):
        raise ValueError("Review ledger is stale, incomplete, or not bound to the held-out protocol")
    decisions_path = Path(ledger["decisions_file"])
    if not decisions_path.is_file() or sha256(decisions_path) != ledger.get("decisions_sha256"):
        raise ValueError("Explicit source-only review decisions changed after curation")
    decisions = unique_by_id(json.loads(decisions_path.read_text())["decisions"])
    protocol, _ = load_protocol(Path(binding["path"]))
    generation_provenance_path = paths["generated_rewrites"].with_suffix(".jsonl.provenance.json")
    generation_journal_path = paths["generated_rewrites"].with_suffix(".jsonl.judgments.jsonl")
    generation_summary_path = paths["generated_rewrites"].with_suffix(".jsonl.summary.json")
    generation = json.loads(generation_provenance_path.read_text())
    require_runtime_profile(generation.get("runtime", {}), protocol)
    config = generation["configuration"]
    summary = json.loads(generation_summary_path.read_text())
    if (config.get("mode") != "generate_rewrites" or config.get("input_sha256") != sha256(paths["inputs"])
            or profile(config, GENERATION_PROFILE_FIELDS) != protocol["common_generation_profile"]
            or summary.get("complete_inputs") != len(original) or summary.get("rewrite_count") != 2*len(original)
            or summary.get("run_fingerprint") != generation["run_fingerprint"]):
        raise ValueError("Held-out model generation was incomplete or differed from the frozen method")
    raw = unique_by_id(read_rows(generation_journal_path))
    if set(raw) != set(original):
        raise ValueError("Held-out generation journal does not contain every original input")
    ledger_rows = unique_by_id(ledger["reviews"])
    if set(decisions) != set(original) or set(ledger_rows) != set(original):
        raise ValueError("Every held-out input must have one explicit review decision")
    for qid, row in reviewed.items():
        if row.get("split") != "heldout" or row.get("evaluation_protocol") != binding:
            raise ValueError("Reviewed input lost its held-out protocol/split binding")
        base = generated[qid]
        rp = row["rewrite_provenance"]
        if (rp.get("generator_run_fingerprint") != generation["run_fingerprint"]
                or rp.get("generator_id") != protocol["common_generation_profile"]["model_id"]
                or rp.get("generator_revision") != protocol["common_generation_profile"]["model_revision"]
                or rp.get("prompt_sha256") != protocol["common_generation_profile"]["rewrite_system_sha256"]
                or rp.get("benchmark_paraphrases_used") is not False or rp.get("image_input_used") is not False
                or raw[qid].get("run_fingerprint") != generation["run_fingerprint"]
                or raw[qid].get("rewrites") != base["rewrites"]
                or rp.get("raw_response_sha256") != hashlib.sha256(raw[qid]["raw_response"].encode()).hexdigest()):
            raise ValueError("Held-out reviewed text lost its actual input-only frozen-model generation lineage")
        edit = rp.get("post_edit", {})
        if (edit.get("source_file_sha256") != sha256(paths["generated_rewrites"])
                or edit.get("source_model_rewrites") != base["rewrites"]
                or edit.get("source_instruction_sha256") != hashlib.sha256(row["instruction"].encode()).hexdigest()
                or edit.get("benchmark_wordings_substituted") is not False or edit.get("candidate_labels_changed") is not False):
            raise ValueError("Held-out post-edit lineage is missing or inconsistent")
        if (decisions[qid].get("status") not in ("pass", "corrected")
                or decisions[qid].get("edits") != edit.get("edits")
                or ledger_rows[qid].get("edits") != edit.get("edits")
                or ledger_rows[qid].get("passed_for_controlled_diagnostic") is not True):
            raise ValueError("Held-out edits differ from their explicit per-input review decisions")
        rebuilt = list(base["rewrites"])
        seen_views = set()
        for change in edit.get("edits", []):
            index = change["view_index"]-1
            if index not in (0, 1) or index in seen_views or change["before"] != rebuilt[index] or not change.get("reason"):
                raise ValueError("Documented held-out edit does not reconstruct the original model wording")
            rebuilt[index] = change["after"]
            seen_views.add(index)
        if rebuilt != row["rewrites"] or ledger_rows[qid].get("scored_rewrites") != rebuilt:
            raise ValueError("Reviewed held-out wording differs from its explicit edit ledger")
    result = {"shard_id": entry["shard_id"], "input_count": len(original),
            "sources": {key: {"path": str(path.resolve()), "sha256": sha256(path)}
                        for key, path in paths.items() if key != "model_scores"},
            "decisions": {"path": str(decisions_path.resolve()), "sha256": sha256(decisions_path)},
            "generation_provenance": {"path": str(generation_provenance_path.resolve()), "sha256": sha256(generation_provenance_path)},
            "generation_journal": {"path": str(generation_journal_path.resolve()), "sha256": sha256(generation_journal_path)},
            "generation_summary": {"path": str(generation_summary_path.resolve()), "sha256": sha256(generation_summary_path)}}
    attempts_path = paths["generated_rewrites"].with_suffix(".jsonl.attempts.jsonl")
    if attempts_path.exists():
        result["generation_attempts"] = {"path": str(attempts_path.resolve()), "sha256": sha256(attempts_path)}
    return result
