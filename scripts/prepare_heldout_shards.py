#!/usr/bin/env python3
"""Freeze balanced, whole-component HELD-OUT shards under the frozen protocol."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from budgeted_cir import CachedQuery, validate_cache
from heldout_contracts import load_protocol


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def json_bytes(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2)+"\n").encode()


def jsonl_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, sort_keys=True, ensure_ascii=False)+"\n" for row in rows).encode()


def unique_by_id(rows: list[dict], field="query_id") -> dict:
    result = {}
    for row in rows:
        key = row[field]
        if key in result:
            raise ValueError(f"Duplicate input ID: {key}")
        result[key] = row
    return result


def prepare_shards(source: Path, expected_queries: Path, strict_manifest: Path,
                   retrieval_provenance: Path, index_signatures: Path,
                   output_dir: Path, protocol_path: Path) -> dict:
    protocol, binding = load_protocol(protocol_path)
    shard_count, expected_count, seed = (protocol[key] for key in ("shard_count", "expected_inputs", "seed"))
    for path, key in ((expected_queries, "expected_queries_sha256"),
                      (strict_manifest, "strict_manifest_sha256"),
                      (index_signatures, "release_index_sha256")):
        if sha256(path) != protocol[key]:
            raise ValueError("A source differs from the frozen held-out protocol: " + str(path))
    source = source.resolve()
    expected_queries = expected_queries.resolve()
    records = unique_by_id(read_rows(source))
    expected = unique_by_id(read_rows(expected_queries))
    if len(records) != expected_count or set(records) != set(expected):
        raise ValueError("Full retrieval output does not cover exactly the intended held-out input IDs")
    strict = unique_by_id(read_rows(strict_manifest), "normalized_query_id")
    eligible_ids = {key for key, row in strict.items() if row.get("eligible") is True and row.get("split") == "heldout"}
    if set(records) != eligible_ids:
        raise ValueError("Held-out retrieval must cover every strict eligible held-out input and no development input")
    retrieval = json.loads(retrieval_provenance.read_text())
    index = set(index_signatures.read_text().splitlines())
    if (retrieval.get("full_release_index_scope") is not True
            or retrieval.get("restricted_gallery") is not False
            or retrieval.get("heldout_inputs_used") is not True
            or retrieval.get("development_inputs_used") is not False
            or retrieval.get("split") != "heldout"
            or retrieval.get("protocol_sha256") != binding["sha256"]
            or retrieval.get("protocol_path") != binding["path"]
            or retrieval.get("n_queries") != expected_count
            or retrieval.get("input_hashes", {}).get("queries") != sha256(expected_queries)
            or retrieval.get("input_hashes", {}).get("release_index") != sha256(index_signatures)):
        raise ValueError("Retrieval provenance does not establish the exact held-out/full-release/protocol scope")
    gallery_size = retrieval.get("n_gallery_images")
    failures = retrieval.get("n_failed_gallery_downloads")
    if not isinstance(gallery_size, int) or not isinstance(failures, int) or gallery_size+failures != len(index):
        raise ValueError("Available and failed gallery counts do not cover the complete released index")
    groups, intents = defaultdict(list), defaultdict(list)
    queries = []
    for query_id in sorted(records):
        row = dict(records[query_id])
        source_query = expected[query_id]
        audited = strict.get(query_id)
        if (row.get("split") != "heldout" or source_query.get("split") != "heldout"
                or audited is None or audited.get("split") != "heldout" or audited.get("eligible") is not True):
            raise ValueError(f"Ineligible or development input: {query_id}")
        reference_group = row.get("reference_group", row.get("component_id"))
        if not reference_group or (row.get("component_id") and row["component_id"] != reference_group):
            raise ValueError("Reference/component aliases disagree")
        for original in (source_query, audited):
            original_group = original.get("reference_group", original.get("component_id"))
            if original_group != reference_group or original["intent_id"] != row["intent_id"]:
                raise ValueError("Reference or intent identity changed after the frozen held-out split")
            if original["instruction"] != row["instruction"]:
                raise ValueError("Original incoming instruction changed during retrieval")
            if original["reference_signature"] != row.get("reference_signature"):
                raise ValueError("Reference signature changed during retrieval")
            if (set(original["positive_candidates"]) != set(row["positives"])
                    or set(original["negative_candidates"]) != set(row["negatives"])):
                raise ValueError("Public relevance labels changed during retrieval")
        if row.get("restricted_gallery") is not False or row.get("gallery_size") != gallery_size:
            raise ValueError("A retrieval row has a different or restricted gallery scope")
        row["reference_group"] = reference_group
        row["component_id"] = reference_group
        row["evaluation_protocol"] = binding
        query = CachedQuery.from_mapping(dict(row, scores=[[0., 0., 0.]]*20))
        if not set(query.candidate_ids) <= index:
            raise ValueError("A candidate signature is outside the released gallery index")
        if row.get("reference_signature") in query.candidate_ids:
            raise ValueError("Reference image leaked into its own candidate shortlist")
        if set(row.get("candidate_images", {})) != set(query.candidate_ids):
            raise ValueError("Candidate image mapping does not cover the unique top twenty")
        for image in [row.get("reference_image"), *row["candidate_images"].values()]:
            if not isinstance(image, str) or not Path(image).is_absolute() or not Path(image).is_file():
                raise ValueError("Shard inputs require existing absolute staged image paths")
        queries.append(query)
        groups[reference_group].append(row)
        intents[query.intent_id].append(row)
    validate_cache(queries)
    if any(len(variants) != 6 for variants in intents.values()):
        raise ValueError("Every intent must retain all six benchmark wording inputs")
    if len(intents) != protocol["expected_intents"] or len(groups) != protocol["expected_reference_components"]:
        raise ValueError("Held-out family/component counts differ from the frozen protocol")
    development_groups = {row["component_id"] for row in strict.values()
                          if row.get("eligible") is True and row.get("split") == "development"}
    if set(groups) & development_groups:
        raise ValueError("Held-out references overlap frozen development components")
    shards = [[] for _ in range(shard_count)]
    assigned_groups = [[] for _ in range(shard_count)]
    group_order = sorted(groups, key=lambda group: (-len(groups[group]),
                         hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(), group))
    for group in group_order:
        target = min(range(shard_count), key=lambda i: (len(shards[i]), len(assigned_groups[i]), i))
        shards[target].extend(groups[group])
        assigned_groups[target].append(group)
    loads = [len(shard) for shard in shards]
    if max(loads)-min(loads) > 6:
        raise ValueError("Whole-component allocation did not achieve balance within one six-wording family")
    output_dir = output_dir.resolve()
    source_provenance = {"retrieval_manifest": str(source), "retrieval_manifest_sha256": sha256(source),
                         "expected_queries": str(expected_queries), "expected_queries_sha256": sha256(expected_queries),
                         "strict_manifest": str(strict_manifest.resolve()), "strict_manifest_sha256": sha256(strict_manifest),
                         "retrieval_provenance": str(retrieval_provenance.resolve()),
                         "retrieval_provenance_sha256": sha256(retrieval_provenance),
                         "release_index_sha256": sha256(index_signatures), "protocol": binding}
    plan = {"source": source_provenance, "protocol": binding, "split": "heldout", "heldout_inputs_used": True,
            "development_inputs_used": False, "review_closure": str(output_dir.parent/"review_closure.json"),
            "full_release_index_scope": True, "gallery_size": gallery_size,
            "failed_gallery_images": failures, "seed": seed, "shard_count": shard_count,
            "input_count": expected_count, "intent_count": len(intents), "reference_groups": len(groups),
            "query_ids": sorted(records), "expected_judgments": expected_count*60,
            "allocation": "Whole-reference components; decreasing size, seeded hash, least-loaded shard",
            "shard_input_counts": loads, "largest_reference_component_inputs": max(map(len, groups.values())),
            "shards": []}
    files = {}
    for i, shard in enumerate(shards):
        shard = sorted(shard, key=lambda row: row["query_id"])
        folder = output_dir/f"shard_{i}"
        content = jsonl_bytes(shard)
        entry = {"shard_id": i, "input_count": len(shard), "intent_count": len({row["intent_id"] for row in shard}),
                 "reference_groups": sorted(assigned_groups[i]), "query_ids": [row["query_id"] for row in shard],
                 "inputs": str(folder/"inputs.jsonl"), "inputs_sha256": hashlib.sha256(content).hexdigest(),
                 "expected_judgments": len(shard)*60,
                 "generated_rewrites": str(folder/"generated_rewrites.jsonl"),
                 "reviewed_rewrites": str(folder/"reviewed_rewrites.jsonl"),
                 "rewrite_review": str(folder/"rewrite_review.json"), "model_scores": str(folder/"model_scores.jsonl")}
        files[folder/"inputs.jsonl"] = content
        files[folder/"inputs.provenance.json"] = json_bytes({"source": source_provenance, **entry})
        plan["shards"].append(entry)
    files[output_dir/"shards.json"] = json_bytes(plan)
    # Complete compatibility preflight before creating any shard artifacts.
    for path, content in files.items():
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Refusing to overwrite incompatible shard artifact: {path}")
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(content)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT/"results/heldout_full/lincir/retrieval_manifest.jsonl")
    parser.add_argument("--expected-queries", type=Path, default=ROOT/"results/heldout_full/queries.jsonl")
    parser.add_argument("--strict-manifest", type=Path, default=ROOT/"results/data_audit/strict_manifest.jsonl")
    parser.add_argument("--retrieval-provenance", type=Path)
    parser.add_argument("--index-signatures", type=Path, default=ROOT/"external/pinpoint-dataset/index_signatures.txt")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"results/heldout_full/shards")
    parser.add_argument("--protocol", type=Path, default=ROOT/"results/heldout_full/protocol.json")
    args = parser.parse_args()
    provenance = args.retrieval_provenance or args.manifest.parent/"retrieval_run.json"
    plan = prepare_shards(args.manifest, args.expected_queries, args.strict_manifest,
                          provenance, args.index_signatures, args.output_dir,
                          args.protocol)
    print(json.dumps({"inputs": plan["input_count"], "intents": plan["intent_count"],
                      "reference_groups": plan["reference_groups"], "expected_judgments": plan["expected_judgments"],
                      "shards": [{k: row[k] for k in ("shard_id", "input_count", "intent_count", "expected_judgments")}
                                 for row in plan["shards"]], "plan": str(args.output_dir/"shards.json")}, indent=2))


if __name__ == "__main__":
    main()
