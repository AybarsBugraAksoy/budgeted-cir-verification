#!/usr/bin/env python3
"""Freeze new-method-unobserved supplemental AP inputs without model inference.

The selected rows are deliberately outside every reference component used by
the completed 165-family study. This is an additional metadata-screened public
PinPoint cohort, not six-wording or independently human-certified validation.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEED = "eee586-group12-breadth-fresh-v1"
ALLOWED_EXCLUSIONS = {"not_complete_six_current", "not_complete_six_historical"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonl(path: Path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def boolean(value: str) -> bool:
    if value not in {"True", "False"}:
        raise ValueError(f"Unexpected historical-comparison Boolean {value!r}")
    return value == "True"


def screen(rows, comparisons):
    by_id = {r["query_id"]: r for r in rows}
    compared = {c["query_id"]: c for c in comparisons}
    if len(by_id) != len(rows) or len(compared) != len(comparisons):
        raise ValueError("Duplicate query IDs in source metadata")
    if set(by_id) != set(compared):
        raise ValueError("Historical comparisons must cover the same source query IDs")
    old_components = {r["component_id"] for r in rows if r["eligible"]}
    changed_components = {
        by_id[c["query_id"]]["component_id"]
        for c in comparisons if boolean(c["changed_ref"])
    }
    stages = {}
    selected = [
        r for r in rows
        if not r["eligible"] and r["exclusions"]
        and set(r["exclusions"]) <= ALLOWED_EXCLUSIONS
    ]

    def count(name, values):
        stages[name] = {
            "rows": len(values),
            "metadata_families": len({r["intent_id"] for r in values}),
            "reference_components": len({r["component_id"] for r in values}),
        }

    count("incomplete_family_only", selected)
    selected = [r for r in selected if r["component_id"] not in old_components]
    count("disjoint_old_study_components", selected)
    selected = [
        r for r in selected
        if boolean(compared[r["query_id"]]["positive_set_unchanged"])
        and boolean(compared[r["query_id"]]["negative_set_unchanged"])
    ]
    count("canonical_labels_unchanged", selected)
    selected = [r for r in selected if r["component_id"] not in changed_components]
    count("no_reference_change_in_entire_component", selected)
    for r in selected:
        if not r["instruction"].strip() or not r["positive_candidates"]:
            raise ValueError("Selected source row has empty instruction or known positives")
        if set(r["positive_candidates"]) & set(r["negative_candidates"]):
            raise ValueError("Selected source row has conflicting labels")
        if r["reference_signature"] in r["positive_candidates"]:
            raise ValueError("Reference image is a known positive")
    return sorted(selected, key=lambda r: r["normalized_query_id"]), stages, old_components


def representatives(rows, seed=SEED):
    groups = {}
    for r in rows:
        groups.setdefault(r["component_id"], []).append(r)
    def key(row):
        value = f"{seed}:{row['normalized_query_id']}".encode()
        return hashlib.sha256(value).hexdigest(), row["normalized_query_id"]
    return sorted((min(group, key=key) for group in groups.values()),
                  key=lambda r: r["normalized_query_id"])


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/breadth_fresh/selection")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Selection destination must be new/empty; do not overwrite a frozen cohort")
    paths = {
        "strict_manifest": ROOT / "results/data_audit/strict_manifest.jsonl",
        "historical_comparison": ROOT / "results/data_audit/reference_comparison.csv",
        "gallery_manifest": ROOT / "results/full_gallery/full_gallery_manifest.jsonl",
        "current_parquet": ROOT / "external/pinpoint-dataset/pinpoint_licensed.parquet",
        "gallery_index": ROOT / "external/pinpoint-dataset/index_signatures.txt",
        "old_development_queries": ROOT / "results/development_full/queries.jsonl",
        "old_heldout_queries": ROOT / "results/heldout_full/queries.jsonl",
        "selector_script": Path(__file__).resolve(),
    }
    rows = jsonl(paths["strict_manifest"])
    with paths["historical_comparison"].open() as f:
        comparisons = list(csv.DictReader(f))
    screened, stages, old_components = screen(rows, comparisons)
    chosen = representatives(screened)
    if len(screened) != 333 or len(chosen) != 96:
        raise ValueError("Pinned supplemental cohort counts changed; investigate instead of adapting silently")
    required = {
        sig for r in screened
        for sig in [r["reference_signature"], *r["positive_candidates"], *r["negative_candidates"]]
    }
    images = {}
    with paths["gallery_manifest"].open() as f:
        for line in f:
            r = json.loads(line)
            if r["signature"] in required and r["decoded"]:
                if r["signature"] in images:
                    raise ValueError("Duplicate required gallery signature")
                if not Path(r["image_path"]).is_file():
                    raise ValueError("Required staged gallery image missing")
                images[r["signature"]] = r
    if set(images) != required:
        raise ValueError("Supplemental reference or annotated image unavailable")
    old_query_ids = {
        str(r.get("normalized_query_id", r["query_id"]))
        for name in ["old_development_queries", "old_heldout_queries"]
        for r in jsonl(paths[name])
    }
    if any(r["normalized_query_id"] in old_query_ids for r in screened):
        raise ValueError("Supplemental pool overlaps an observed principal-study query")
    def project(r):
        ref = images[r["reference_signature"]]
        return {
            "query_id": r["normalized_query_id"],
            "normalized_query_id": r["normalized_query_id"],
            "source_query_id": r["query_id"],
            "intent_id": r["intent_id"],
            "component_id": r["component_id"],
            "reference_group": r["component_id"],
            "reference_signature": r["reference_signature"],
            "reference_image_path": ref["image_path"],
            "reference_image_sha256": ref["sha256"],
            "instruction": r["instruction"],
            "positive_candidates": r["positive_candidates"],
            "negative_candidates": r["negative_candidates"],
            "source_metadata_family_size": r["family_size"],
            "original_strict_exclusions": r["exclusions"],
            "split": "fresh_supplemental_ap_validation",
            "evaluation_wordings_per_component": 1,
            "semantic_validation": "metadata-screened public labels; no independent human certification",
        }
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.jsonl"
    pool_path = output / "screened_rows.jsonl"
    write_jsonl(manifest_path, [project(r) for r in chosen])
    write_jsonl(pool_path, [project(r) for r in screened])
    summary = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "SELECTION_FIXED_BEFORE_NEW_METHOD_RETRIEVAL_OR_VERIFIER_OUTPUTS",
        "source_files": {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()},
        "screening_stages": stages,
        "selection_seed": SEED,
        "selection_rule": "For each component choose the row minimizing SHA256(seed + ':' + normalized_query_id); ties use query ID",
        "all_screened_rows": {"path": str(pool_path), "sha256": sha256(pool_path), "rows": len(screened)},
        "manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path), "queries": len(chosen)},
        "selected_query_ids": [r["normalized_query_id"] for r in chosen],
        "selected_component_ids": sorted(r["component_id"] for r in chosen),
        "old_observed_study_components": sorted(old_components),
        "component_intersection_with_old_study": [],
        "missing_reference_images": 0,
        "missing_known_positive_images": 0,
        "missing_annotated_negative_images": 0,
        "labels_modified": False,
        "new_model_inference_run_by_selector": False,
        "method_output_definition": "New LinCIR query retrieval rankings and new Qwen candidate judgments for these selected incoming instructions; no such outcomes are used by this selection script",
        "public_audit_limits": [
            "Public metadata and released-baseline caches were audited globally earlier; labels and all public information are not claimed never seen.",
            "New-method outcomes, not the existence of public labels, are prospectively reserved.",
            "No candidate-score or coverage-based selection of representatives is permitted.",
            "No authoritative relabeling or historical-image reconstruction was performed.",
            "This supplementary cohort is not an official complete-six-wording PinPoint benchmark or an external dataset.",
            "Canonical label/reference metadata stability does not establish semantic correctness or historical visual identity.",
        ],
        "planned_comparison": "If separately frozen development advancement gate passes, compare Original50 against Original20 formed from the first20 of the same50 new scores; one input/component AP evaluation only",
        "six_wording_robustness_claim": False,
        "requires_separate_evaluation_protocol_before_inference": True,
    }
    (output / "selection.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(output), "screened_rows": len(screened), "selected_queries": len(chosen),
                      "selected_components": len({r["component_id"] for r in chosen}),
                      "manifest_sha256": sha256(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
