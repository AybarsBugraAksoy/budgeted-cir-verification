#!/usr/bin/env python3
"""Apply explicit source-bound review decisions; never generate or judge rewrites."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from prepare_development_shards import json_bytes, jsonl_bytes, read_rows, sha256, unique_by_id
from merge_development_scores import preserve_inputs


def curate(shard_dir: Path, decisions_path: Path, expected_count=54) -> dict:
    shard_dir = shard_dir.resolve()
    source = shard_dir/"generated_rewrites.jsonl"
    reviewed_path = shard_dir/"reviewed_rewrites.jsonl"
    review_path = shard_dir/"rewrite_review.json"
    score_provenance = shard_dir/"model_scores.jsonl.provenance.json"
    generated_hash = sha256(source)
    generated = unique_by_id(read_rows(source))
    original = unique_by_id(read_rows(shard_dir/"inputs.jsonl"))
    if len(generated) != expected_count or len(original) != expected_count:
        raise ValueError("Review must cover the complete expected shard input count")
    preserve_inputs(original, generated, "Generated rewrite source")
    decisions = json.loads(decisions_path.read_text())
    if decisions.get("source_generation_sha256") != generated_hash:
        raise ValueError("Review decisions have a stale or incorrect generated-source hash")
    reviewer = decisions.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Review decisions must name the actual reviewer")
    decision_rows = decisions.get("decisions")
    if not isinstance(decision_rows, list):
        raise ValueError("Review decisions must be an explicit per-input list")
    by_id = unique_by_id(decision_rows)
    if set(by_id) != set(generated):
        raise ValueError("Every intended input requires exactly one explicit review decision")
    outputs, reviews = [], []
    edited_count = 0
    for query_id in sorted(generated):
        source_row = generated[query_id]
        row = copy.deepcopy(source_row)
        decision = by_id[query_id]
        status = decision.get("status")
        edits = decision.get("edits")
        notes = decision.get("notes", "")
        if status not in ("pass", "corrected") or not isinstance(edits, list) or not isinstance(notes, str):
            raise ValueError("Each decision must explicitly pass/correct the input and provide an edits list")
        if (status == "pass" and edits) or (status == "corrected" and not edits):
            raise ValueError("Pass decisions cannot contain edits; corrected decisions require actual edits")
        texts = row.get("rewrites")
        if not isinstance(texts, list) or len(texts) != 2 or any(not isinstance(text, str) for text in texts):
            raise ValueError("Frozen generated source does not contain two rewrite strings")
        changed_views = set()
        for edit in edits:
            view = edit.get("view_index")
            if not isinstance(view, int) or isinstance(view, bool) or view not in (1, 2) or view in changed_views:
                raise ValueError("Edits must identify each changed view exactly once using index 1 or 2")
            if edit.get("before") != source_row["rewrites"][view-1]:
                raise ValueError("Edit before-text differs from the exact frozen model-generated wording")
            after, reason = edit.get("after"), edit.get("reason")
            if (not isinstance(after, str) or not after.strip() or after == edit["before"]
                    or not isinstance(reason, str) or not reason.strip()):
                raise ValueError("Each correction requires changed nonempty text and a documented reason")
            texts[view-1] = after
            changed_views.add(view)
        if (any(not text.strip() for text in texts)
                or len({row["instruction"].strip(), *(text.strip() for text in texts)}) != 3):
            raise ValueError("Final rewrites must be nonempty, distinct, and different from the original input")
        instruction_hash = hashlib.sha256(row["instruction"].encode()).hexdigest()
        rp = row.get("rewrite_provenance", {})
        if (rp.get("source_query_id") != query_id or rp.get("source_instruction_sha256") != instruction_hash
                or rp.get("benchmark_paraphrases_used") is not False or rp.get("image_input_used") is not False):
            raise ValueError("Generated source lacks consistent input-only rewrite lineage")
        rp["semantic_review"] = "AI-assisted source-instruction review for controlled diagnostic"
        rp["construction"] = "frozen-model generation followed by documented AI-assisted review/correction"
        rp["post_edit"] = {"source_file": str(source), "source_file_sha256": generated_hash,
            "source_model_rewrites": list(source_row["rewrites"]), "source_instruction_sha256": instruction_hash,
            "edits": copy.deepcopy(edits), "reviewer": reviewer, "review_status": status, "notes": notes,
            "benchmark_wordings_substituted": False, "candidate_labels_changed": False}
        row["rewrite_provenance"] = rp
        outputs.append(row)
        edited_count += len(edits)
        reviews.append({"query_id": query_id, "instruction": row["instruction"],
            "source_model_rewrites": list(source_row["rewrites"]), "scored_rewrites": list(texts),
            "status": status, "edits": copy.deepcopy(edits), "notes": notes,
            "passed_for_controlled_diagnostic": True})
    preserve_inputs(original, unique_by_id(outputs), "Curated rewrite output")
    content = jsonl_bytes(outputs)
    ledger = {"reviewer": reviewer,
        "reviewer_scope": "AI-assisted project-context review; not independent human certification",
        "scope": "Controlled AI-reviewed paraphrase-allocation diagnostic; not fully automatic end-to-end CIR",
        "semantic_equivalence_note": "Explicit review decisions and lexical checks do not prove semantic equivalence",
        "source_generation_file": str(source), "source_generation_sha256": generated_hash,
        "scored_rewrite_file": str(reviewed_path), "source_sha256": hashlib.sha256(content).hexdigest(),
        "decisions_file": str(decisions_path.resolve()), "decisions_sha256": sha256(decisions_path),
        "inputs_reviewed": len(outputs), "rewrites_reviewed": 2*len(outputs), "rewrites_edited": edited_count,
        "inputs_corrected": sum(row["status"] == "corrected" for row in reviews),
        "passed_for_diagnostic_scoring": True, "original_generations_preserved": True,
        "readonly_candidate_contract": {"original_instructions_changed": False, "candidate_order_changed": False,
            "public_labels_changed": False, "reference_grouping_changed": False,
            "full_gallery_scope_changed": False, "benchmark_wordings_substituted": False},
        "reviews": reviews}
    files = {reviewed_path: content, review_path: json_bytes(ledger)}
    if score_provenance.exists() and any(not path.exists() or path.read_bytes() != data for path, data in files.items()):
        raise ValueError("Scoring provenance already exists; refusing to change its reviewed input or review ledger")
    if sha256(source) != generated_hash:
        raise ValueError("Frozen generated source changed while review decisions were being applied")
    for path, data in files.items():
        if not path.exists() or path.read_bytes() != data:
            temporary = path.with_suffix(path.suffix+".tmp")
            temporary.write_bytes(data)
            temporary.replace(path)
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dir", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--expected-count", type=int, default=54)
    args = parser.parse_args()
    result = curate(args.shard_dir, args.decisions, args.expected_count)
    print(json.dumps({key: result[key] for key in
                     ("inputs_reviewed", "rewrites_reviewed", "rewrites_edited", "inputs_corrected",
                      "source_generation_sha256", "source_sha256", "passed_for_diagnostic_scoring")}, indent=2))


if __name__ == "__main__":
    main()
