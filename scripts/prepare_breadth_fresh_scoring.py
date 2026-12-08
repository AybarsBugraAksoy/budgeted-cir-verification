#!/usr/bin/env python3
"""Prepare 96 prospective supplemental AP inputs for original-only top50 scoring.

No generated wording is used. All 50 original-wording judgments are collected;
Original20 later uses the first20 of this exact same realized score cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from prepare_breadth_scoring import ROOT, by_id, json_bytes, jsonl_bytes, read_rows, sha256, write_new_files


BASE = ROOT / "results/breadth_fresh"


def verify_protocol_sources(path: Path, required=()):
    path = path.resolve()
    sidecar = path.with_suffix(".sha256")
    if not sidecar.is_file() or sidecar.read_text().split()[0] != sha256(path):
        raise ValueError("Frozen protocol sidecar missing or digest mismatched")
    protocol = json.loads(path.read_text())
    bound = set()
    artifacts = protocol.get("source_artifacts")
    if not artifacts:
        raise ValueError("Protocol lacks a source hash contract")
    for item in artifacts:
        p = Path(item["path"])
        p = p.resolve() if p.is_absolute() else (ROOT / p).resolve()
        if p in bound or sha256(p) != item["sha256"]:
            raise ValueError(f"Duplicate or changed frozen protocol source: {p}")
        bound.add(p)
    if not {Path(p).resolve() for p in required} <= bound:
        raise ValueError("Protocol omits a required fresh-study source")
    return protocol


def label_set(row, primary, alternate):
    values = row.get(primary, row.get(alternate))
    if not isinstance(values, list) or len(set(values)) != len(values):
        raise ValueError("Labels must be distinct explicit source signatures")
    return set(values)


def prepare(expanded_path: Path, output: Path, parent_protocol: Path,
            selection_manifest: Path, selection_summary: Path):
    expanded_path, output, parent_protocol, selection_manifest, selection_summary = [
        p.resolve() for p in (expanded_path, output, parent_protocol, selection_manifest, selection_summary)
    ]
    verify_protocol_sources(parent_protocol, [Path(__file__), selection_manifest, selection_summary])
    selection = json.loads(selection_summary.read_text())
    if sha256(selection_manifest) != selection["manifest"]["sha256"]:
        raise ValueError("Prospectively fixed supplemental query selection changed")
    for item in selection["source_files"].values():
        if sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError("Supplemental selection source changed")
    originals = by_id(read_rows(selection_manifest))
    expanded = by_id(read_rows(expanded_path))
    if len(originals) != 96 or set(originals) != set(expanded):
        raise ValueError("Require all96 fixed prospective inputs without omissions")
    if len({r["component_id"] for r in originals.values()}) != 96:
        raise ValueError("Supplemental AP study requires exactly one input per component")
    if {r["component_id"] for r in originals.values()} & set(selection["old_observed_study_components"]):
        raise ValueError("Fresh supplemental inputs overlap an observed old-study component")
    inputs = {}
    for qid in sorted(originals):
        original, row = originals[qid], expanded[qid]
        for key in ("intent_id", "component_id", "reference_signature", "instruction"):
            if row.get(key) != original[key]:
                raise ValueError(f"Fresh retrieval altered source {key}: {qid}")
        positives = label_set(row, "positives", "positive_candidates")
        negatives = label_set(row, "negatives", "negative_candidates")
        if (positives != set(original["positive_candidates"])
                or negatives != set(original["negative_candidates"])
                or not positives or positives & negatives):
            raise ValueError("Fresh retrieval changed source labels or introduced contradiction")
        candidates = row["candidate_ids"]
        if (len(candidates) != 50 or len(set(candidates)) != 50
                or row["reference_signature"] in candidates
                or set(row["candidate_images"]) != set(candidates)
                or row.get("restricted_gallery") is not False
                or row.get("gallery_size") != 109598):
            raise ValueError("Require unique full-gallery top50 with reference exclusion")
        if row.get("evaluation_protocol") != {"path": str(parent_protocol), "sha256": sha256(parent_protocol)}:
            raise ValueError("Retrieval record does not bind the prospective parent protocol")
        reference = row.get("reference_image", row.get("reference_image_path"))
        if reference != original["reference_image_path"]:
            raise ValueError("Fresh retrieval changed the fixed reference path")
        item = {
            "query_id": qid, "intent_id": original["intent_id"],
            "reference_group": original["component_id"], "component_id": original["component_id"],
            "reference_signature": original["reference_signature"], "instruction": original["instruction"],
            "reference_image": reference, "positives": sorted(positives), "negatives": sorted(negatives),
            "split": "fresh_external", "cohort_split": "fresh_supplemental_ap_validation",
            "cohort_origin": "same-gallery supplemental public PinPoint cohort",
            "restricted_gallery": False, "gallery_size": 109598,
            "candidate_ids": candidates, "candidate_images": row["candidate_images"],
            "candidate_ranks": list(range(1, 51)), "parent_top20_candidate_ids": [],
            "score_view_count": 1, "score_instruction_source": "original incoming instruction only",
            "evaluation_wordings_per_component": 1,
        }
        for image in [reference, *item["candidate_images"].values()]:
            if not isinstance(image, str) or not Path(image).is_absolute() or not Path(image).is_file():
                raise ValueError("Fresh collector images must be existing absolute staged paths")
        inputs[qid] = item
    baseline = ROOT / "results/development_full/shards/shard_0/model_scores.jsonl.provenance.json"
    sources = [expanded_path, selection_manifest, selection_summary, parent_protocol, baseline, Path(__file__).resolve()]
    plan = {
        "study": "breadth_fresh_supplemental_ap_validation", "split": "fresh_external",
        "cohort_split": "fresh_supplemental_ap_validation",
        "cohort_origin": "same-gallery supplemental PinPoint; not a different external dataset",
        "heldout_inputs_used": False, "input_count": 96, "reference_components": 96,
        "shard_count": 4, "candidate_rank_start": 1, "candidate_rank_end": 50,
        "new_candidates_per_input": 50, "views_per_candidate": 1, "expected_new_judgments": 4800,
        "baseline_top20_scores_reused": False,
        "original20_rule": "First20 candidates and their scores from this same freshly collected top50 cache",
        "source_artifacts": [{"path": str(p), "sha256": sha256(p)} for p in sources],
        "six_wording_robustness_claim": False, "shards": [],
    }
    files = {}
    ordered = list(inputs)
    for shard_id in range(4):
        qids = ordered[shard_id::4]
        rows = [inputs[qid] for qid in qids]
        folder = output / f"shard_{shard_id}"
        content = jsonl_bytes(rows)
        entry = {
            "shard_id": shard_id, "input_count": 24, "query_ids": qids,
            "reference_groups": sorted(r["reference_group"] for r in rows),
            "expected_new_judgments": 1200, "inputs": str(folder / "inputs.jsonl"),
            "inputs_sha256": hashlib.sha256(content).hexdigest(),
            "model_scores": str(folder / "model_scores.jsonl"),
            "baseline_score_provenance": str(baseline),
            "baseline_score_provenance_sha256": sha256(baseline),
        }
        if len(rows) != 24:
            raise ValueError("Each fresh shard must contain24 one-input components")
        plan["shards"].append(entry)
        files[folder / "inputs.jsonl"] = content
    files[output / "shards.json"] = json_bytes(plan)
    write_new_files(files)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", type=Path, default=BASE / "lincir/retrieval_manifest.jsonl")
    parser.add_argument("--output", type=Path, default=BASE / "shards")
    parser.add_argument("--protocol", type=Path, default=BASE / "protocol.json")
    parser.add_argument("--selection-manifest", type=Path, default=BASE / "selection/manifest.jsonl")
    parser.add_argument("--selection-summary", type=Path, default=BASE / "selection/selection.json")
    args = parser.parse_args()
    plan = prepare(args.expanded, args.output, args.protocol, args.selection_manifest, args.selection_summary)
    print(json.dumps({"inputs": plan["input_count"], "judgments": plan["expected_new_judgments"],
                      "plan": str(args.output / "shards.json")}, indent=2))


if __name__ == "__main__":
    main()
