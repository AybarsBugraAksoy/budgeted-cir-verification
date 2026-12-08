#!/usr/bin/env python3
"""Prepare a separate adaptive-depth replay from immutable real score caches.

This performs no inference. Labels and the extra thirty verifier scores are
retained for offline evaluation only; feature construction receives neither.
The supplemental cohort has already been observed and is retrospective here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from adaptive_depth_features import ACTIONS, FEATURE_NAMES, build_features

SCHEMA_VERSION = "adaptive_depth_inputs_v1"
DEV_SOURCES = {
    "retrieval_manifest": "results/breadth_development/coverage/top100_manifest.jsonl",
    "original20_cache": "results/development_full/model_scores.jsonl",
    "additional30_cache": "results/breadth_development/novel_scores.jsonl",
    "reference_rankings": "results/breadth_development/rankings.jsonl",
}
SUPPLEMENT_SOURCES = {
    "retrieval_manifest": "results/breadth_fresh/lincir/retrieval_manifest.jsonl",
    "original50_cache": "results/breadth_fresh/model_scores.jsonl",
    "reference_rankings": "results/breadth_fresh/rankings.jsonl",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_index(path: Path) -> dict[str, dict]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        query_id = row["query_id"]
        if not isinstance(query_id, str) or query_id in result:
            raise ValueError(f"Invalid or duplicate query ID in {path}: {query_id!r}")
        result[query_id] = row
    return result


def require(condition: bool, description: str) -> None:
    if not condition:
        raise ValueError(description)


def static_action(candidate_ids: list[str], scores: list[float], depth: int,
                  positives: set[str], negatives: set[str]) -> dict:
    """Rank a retrieval prefix globally, retaining retrieval order for ties."""
    require(depth in ACTIONS, "Unsupported fixed verification depth")
    require(len(candidate_ids) >= depth and len(scores) >= depth,
            "Missing candidate identities or verifier scores")
    require(len(set(candidate_ids)) == len(candidate_ids), "Duplicate candidate")
    require(bool(positives) and not positives & negatives,
            "AP requires nonempty, disjoint public positive/negative sets")
    for score in scores[:depth]:
        require(isinstance(score, (int, float)) and not isinstance(score, bool)
                and math.isfinite(score) and 0 <= score <= 1,
                "Verifier support must be finite and within [0,1]")
    indices = sorted(range(depth), key=lambda index: (-scores[index], index))
    ranking = [candidate_ids[index] for index in indices]
    hits, total = 0, 0.0
    for rank, candidate in enumerate(ranking[:10], start=1):
        if candidate in positives:
            hits += 1
            total += hits / rank
    return {
        "ranking": ranking,
        "ap10": total / min(10, len(positives)),
        "explicit_negative_rate10": sum(x in negatives for x in ranking[:10]) / 10,
        "unjudged_rate10": sum(x not in positives and x not in negatives
                               for x in ranking[:10]) / 10,
        "logical_checks": depth,
    }


def check_identity_metadata(metadata: dict, other: dict, query_id: str) -> None:
    for name in ("intent_id", "component_id", "reference_group"):
        require(metadata[name] == other[name], f"{query_id}: {name} mismatch")
    for name in ("positives", "negatives"):
        require(set(metadata[name]) == set(other[name]),
                f"{query_id}: public {name} mismatch")


def build_row(metadata: dict, candidate_ids: list[str], scores: list[float],
              cohort: str) -> dict:
    """Keep inference features explicitly separate from offline outcomes."""
    query_id = metadata["query_id"]
    require(candidate_ids == metadata["candidate_ids"][:50],
            f"{query_id}: real cache and retrieval order differ")
    require(len(candidate_ids) == len(scores) == 50,
            f"{query_id}: exactly fifty actual p0 scores are required")
    require(metadata["reference_signature"] not in candidate_ids,
            f"{query_id}: reference image occurs in its candidate pool")
    require(metadata["component_id"] == metadata["reference_group"],
            f"{query_id}: reference component aliases differ")
    require(len(metadata["positives"]) == len(set(metadata["positives"]))
            and len(metadata["negatives"]) == len(set(metadata["negatives"])),
            f"{query_id}: duplicate public label")
    retrieval_scores = metadata["retrieval_scores"][:50]
    require(len(retrieval_scores) == 50, f"{query_id}: missing top50 cosines")
    positives, negatives = set(metadata["positives"]), set(metadata["negatives"])
    # Only these two arguments cross the inference feature boundary. In
    # particular, p0[20:] and all relevance labels remain outside that call.
    features = build_features(retrieval_scores, scores[:20])
    actions = {str(depth): static_action(candidate_ids, scores, depth, positives, negatives)
               for depth in ACTIONS}
    return {
        "schema_version": SCHEMA_VERSION,
        "cohort": cohort,
        "query_id": query_id,
        "intent_id": metadata["intent_id"],
        "component_id": metadata["component_id"],
        "reference_group": metadata["reference_group"],
        "reference_signature": metadata["reference_signature"],
        "instruction": metadata["instruction"],
        "feature_names": list(FEATURE_NAMES),
        "feature_values": [features[name] for name in FEATURE_NAMES],
        "features": features,
        "candidate_ids": candidate_ids,
        "retrieval_scores": retrieval_scores,
        "original_scores": scores,
        "positives": sorted(positives),
        "negatives": sorted(negatives),
        "actions": actions,
        "scope": ("development; all six native wordings kept; previously observed outcomes"
                  if cohort == "development" else
                  "already-observed same-dataset supplement; retrospective descriptive controls; "
                  "one wording per component; excluded from router selection"),
        "provenance": {
            "pointwise_support": "Actual cached original-instruction Qwen p0; no new inference",
            "features": "Retrieval top50 cosine scores + actual original-instruction first20 p0 only; no text features",
            "ranking": "Global descending p0 within firstK; exact ties prefer initial retrieval rank",
            "labels": "Public known positives and explicit negatives; remaining candidates unjudged",
        },
    }


def validate_cohort(rows: list[dict], cohort: str) -> None:
    expected_rows, expected_groups, expected_wordings = (
        (216, 36, 6) if cohort == "development" else (96, 96, 1))
    require(len(rows) == expected_rows, f"{cohort}: wrong query count")
    for field in ("component_id", "intent_id", "reference_group"):
        counts = Counter(row[field] for row in rows)
        require(len(counts) == expected_groups
                and set(counts.values()) == {expected_wordings},
                f"{cohort}: wrong {field} grouping")
    for key, value in (("component_id", "intent_id"), ("intent_id", "component_id")):
        associations = defaultdict(set)
        for row in rows:
            associations[row[key]].add(row[value])
        require(all(len(items) == 1 for items in associations.values()),
                f"{cohort}: component/family association is not one-to-one")


def prepare_development(root: Path) -> list[dict]:
    sources = {key: read_index(root / name) for key, name in DEV_SOURCES.items()}
    metadata = sources["retrieval_manifest"]
    require(all(set(source) == set(metadata) for source in sources.values()),
            "DEV source query IDs differ")
    rows = []
    for query_id in sorted(metadata):
        meta = metadata[query_id]
        original = sources["original20_cache"][query_id]
        additional = sources["additional30_cache"][query_id]
        reference = sources["reference_rankings"][query_id]
        check_identity_metadata(meta, original, query_id)
        check_identity_metadata(meta, additional, query_id)
        require(len(original["scores"]) == 20
                and all(len(values) == 3 for values in original["scores"]),
                f"{query_id}: wrong original cached score dimensions")
        require(additional["candidate_ranks"] == list(range(21, 51)),
                f"{query_id}: wrong additional candidate ranks")
        ids = original["candidate_ids"] + additional["candidate_ids"]
        scores = [values[0] for values in original["scores"]] + additional["scores"]
        require(ids == reference["candidate_ids"] and scores == reference["original_scores"],
                f"{query_id}: derived breadth scores differ from actual caches")
        row = build_row(meta, ids, scores, "development")
        for depth in (20, 50):
            require(row["actions"][str(depth)]["ranking"]
                    == reference["rankings"][f"original{depth}"],
                    f"{query_id}: existing Original{depth} ranking not reproduced")
        rows.append(row)
    validate_cohort(rows, "development")
    return rows


def prepare_supplement(root: Path) -> list[dict]:
    sources = {key: read_index(root / name) for key, name in SUPPLEMENT_SOURCES.items()}
    metadata = sources["retrieval_manifest"]
    require(all(set(source) == set(metadata) for source in sources.values()),
            "Supplement source query IDs differ")
    rows = []
    for query_id in sorted(metadata):
        meta = metadata[query_id]
        actual = sources["original50_cache"][query_id]
        reference = sources["reference_rankings"][query_id]
        check_identity_metadata(meta, actual, query_id)
        require(actual["candidate_ranks"] == list(range(1, 51)),
                f"{query_id}: supplement candidate ranks differ")
        require(actual["candidate_ids"] == reference["candidate_ids"]
                and actual["scores"] == reference["original_scores"],
                f"{query_id}: supplement ranking source differs from actual cache")
        row = build_row(meta, actual["candidate_ids"], actual["scores"],
                        "retrospective_supplement")
        for depth in (20, 50):
            require(row["actions"][str(depth)]["ranking"]
                    == reference["rankings"][f"original{depth}"],
                    f"{query_id}: supplement Original{depth} ranking not reproduced")
        rows.append(row)
    validate_cohort(rows, "retrospective_supplement")
    return rows


def mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def summarize_static(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["intent_id"]].append(row)
    summary = {}
    for depth in ACTIONS:
        key = str(depth)
        summary[key] = {
            "mean_ap10": mean([mean([r["actions"][key]["ap10"] for r in group])
                               for group in groups.values()]),
            "worst_wording_ap10": (
                mean([min(r["actions"][key]["ap10"] for r in group)
                      for group in groups.values()])
                if all(len(group) == 6 for group in groups.values()) else None),
            "explicit_negative_rate10": mean([r["actions"][key]["explicit_negative_rate10"]
                                               for r in rows]),
            "unjudged_rate10": mean([r["actions"][key]["unjudged_rate10"] for r in rows]),
            "logical_checks_per_query": depth,
            "logical_checks_total": depth * len(rows),
        }
    return {"query_count": len(rows), "family_count": len(groups),
            "component_count": len({r["component_id"] for r in rows}),
            "actions": summary}


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def jsonl_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, sort_keys=True, ensure_ascii=False,
                              allow_nan=False) + "\n" for row in rows).encode("utf-8")


def write_guarded(path: Path, data: bytes, overwrite: bool) -> None:
    if path.exists() and path.read_bytes() != data and not overwrite:
        raise ValueError(f"Changed existing output {path}; use --overwrite explicitly")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("results/adaptive_depth"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    source_names = sorted(set(DEV_SOURCES.values()) | set(SUPPLEMENT_SOURCES.values()))
    source_hashes = {name: sha256(root / name) for name in source_names}
    development, supplement = prepare_development(root), prepare_supplement(root)
    require(not ({r["component_id"] for r in development}
                 & {r["component_id"] for r in supplement}),
            "Development and supplement reference components overlap")
    artifacts = {
        "development_inputs.jsonl": jsonl_bytes(development),
        "retrospective_supplement_inputs.jsonl": jsonl_bytes(supplement),
        "static_controls.json": json_bytes({
            "schema_version": SCHEMA_VERSION,
            "development": summarize_static(development),
            "retrospective_supplement": summarize_static(supplement),
            "interpretation": "Descriptive cached-score replay, not new validation; logical check "
                              "counts are not measured runtime or end-to-end efficiency.",
        }),
    }
    require(source_hashes == {name: sha256(root / name) for name in source_names},
            "A cached source changed while preparing the new replay")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "actions": list(ACTIONS),
        "feature_names": list(FEATURE_NAMES),
        "source_sha256": source_hashes,
        "artifact_sha256": {name: hashlib.sha256(data).hexdigest()
                            for name, data in artifacts.items()},
        "development_counts": {"queries": 216, "families": 36, "components": 36,
                               "native_wordings_per_family": 6},
        "retrospective_supplement_counts": {"queries": 96, "families": 96,
                                            "components": 96, "wordings_per_component": 1},
        "checks": {
            "real_cache_full50_score_and_identity_alignment": True,
            "exact_reproduction_of_original20_and_original50_rankings": True,
            "public_label_and_component_metadata_alignment": True,
            "reference_excluded_and_unique_candidates": True,
            "development_all_six_native_wordings_retained": True,
            "supplement_components_disjoint_from_development": True,
            "source_hashes_unchanged_during_preparation": True,
            "feature_function_receives_no_labels_or_post20_verifier_scores": True,
        },
        "new_inference_calls": 0,
        "supplement_scope": "Previously observed same-PinPoint supplement; retrospective "
                            "descriptive controls only; excluded from router selection.",
    }
    # Validate all destinations before any write, avoiding a partial update if
    # an existing output differs and --overwrite was not explicitly supplied.
    artifacts["preparation_summary.json"] = json_bytes(summary)
    for name, data in artifacts.items():
        path = output / name
        require(args.overwrite or not path.exists() or path.read_bytes() == data,
                f"Changed existing output {path}; use --overwrite explicitly")
    for name, data in artifacts.items():
        write_guarded(output / name, data, args.overwrite)
    print(json.dumps({"status": "PASS", "output_dir": str(output),
                      "query_counts": {"development": len(development),
                                       "retrospective_supplement": len(supplement)},
                      "artifact_sha256": summary["artifact_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
