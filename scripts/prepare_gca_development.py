#!/usr/bin/env python3
"""Prepare all216 fixed-setting DEV queries, reusing the exact72 pilot inputs."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gca_development_io as io


def write_exact(path, value, jsonl=False):
    content = ("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in value)
               if jsonl else json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f"Refusing incompatible overwrite of prepared artifact: {path}")
    if not path.exists(): path.write_bytes(content)


def prepare(output):
    output = Path(output).resolve()
    (output / "logs").mkdir(parents=True, exist_ok=True)
    (output / "runtime_audit").mkdir(parents=True, exist_ok=True)
    model_integrity = output / "model_integrity.json"
    if not model_integrity.is_file():
        raise ValueError("Root must verify/pin the actual checkpoint in model_integrity.json before preparation")
    plans, contexts = io.canonical_dataset()
    reused = sorted(io.read(io.PILOT / "manifest.json")["query_ids"])
    pilot_inputs = [r for r in contexts if r["query_id"] in reused]
    if len(reused) != 12 or len(pilot_inputs) != 72 or io.rows(io.PILOT / "inputs.jsonl") != pilot_inputs:
        raise ValueError("Exact unchanged72 pilot input rows are required")
    pilot_protocol = io.PILOT / "protocol.json"
    oldsha = pilot_protocol.with_suffix(".sha256").read_text().split()[0]
    io.verify_protocol(pilot_protocol, oldsha)
    if io.read(io.PILOT / "independent_audit.json").get("status") not in ("PASS", "pass"):
        # Existing auditor uses audit_passed rather than status in some versions.
        report = io.read(io.PILOT / "independent_audit.json")
        if not (report.get("audit_passed") is True or report.get("passed") is True):
            raise ValueError("Exact pilot evidence must already have a passing independent audit")
    assignments = io.shard_queries([r["query_id"] for r in plans], reused)
    pilot_paths = [io.PILOT / name for name in ("protocol.json", "protocol.sha256", "manifest.json", "inputs.jsonl",
        "setwise_scores.jsonl", "setwise_scores.jsonl.judgments.jsonl", "setwise_scores.jsonl.batches.jsonl",
        "setwise_scores.jsonl.provenance.json", "setwise_scores.jsonl.summary.json", "independent_audit.json", "audit_utf8_amendment.json")]
    fixed = [io.PUBLIC, io.ORIGINAL, io.GALLERY, io.PROMPT, Path(io.__file__), Path(__file__).resolve(),
             Path(io.scorer.__file__), Path(io.controller.__file__), Path(io.frozen.__file__),
             ROOT / "results/model_pilot/model_checksums.json", model_integrity,
             ROOT / "scripts/verify_gca_model_integrity.py"]
    sources = [io.artifact(p) for p in fixed + pilot_paths]
    pins = io.hash_images(contexts, check_gallery=True)
    # Validate unchanged real72 scores, profile, hashes and complete batch ledger before declaring reuse.
    profile = io.read(io.PILOT / "setwise_scores.jsonl.provenance.json")["configuration"]
    io.audit_run(io.PILOT / "setwise_scores.jsonl", pilot_inputs, oldsha, profile, pins, True)
    shards = []
    for index, queries in enumerate(assignments):
        folder = output / "shards" / f"shard_{index}"
        shards.append({"shard_id": index, "query_ids": queries,
            "manifest_path": str(folder / "manifest.json"), "inputs_path": str(folder / "inputs.jsonl"),
            "cache_path": str(folder / "setwise_scores.jsonl"), "query_count": 51, "expected_judgments": 306})
    manifest = {"study": "gca-fixed-setting-development-v1", "split": "development",
        "query_count": 216, "family_count": 36, "group_count": 648, "expected_judgments": 1296,
        "new_query_count": 204, "new_contexts": 1224, "reused_contexts": 72,
        "query_ids": [p["query_id"] for p in plans],
        "new_query_ids": sorted({p["query_id"] for p in plans} - set(reused)),
        "reused_pilot_query_ids": reused, "shard_seed": io.SHARD_SEED,
        "shard_rule": "Sort remaining query IDs by SHA256(seed + ':' + query_id), distribute round-robin modulo4, sort within shards",
        "controller_config": asdict(io.controller.GCAConfig()), "queries": plans, "shards": shards,
        "source_artifacts": sources,
        "scope": "Complete observed DEVELOPMENT fixed-setting study, not unseen-query validation. Only1224 new contexts are collected;72 original pilot records remain unchanged."}
    write_exact(output / "all_images.json", pins)
    write_exact(output / "inputs.jsonl", contexts, True)
    write_exact(output / "manifest.json", manifest)
    shared_sources = [io.artifact(output / name) for name in ("manifest.json", "inputs.jsonl", "all_images.json")]
    for shard in shards:
        selected = [r for r in contexts if r["query_id"] in shard["query_ids"]]
        descriptor = {**shard, "role": "gca-development-shard", "central_directory": str(output),
                      "source_artifacts": shared_sources}
        write_exact(Path(shard["manifest_path"]), descriptor)
        write_exact(Path(shard["inputs_path"]), selected, True)
    io.validate_central(output)
    return {"queries": 216, "contexts": 1296, "reused_contexts": 72, "new_contexts": 1224,
            "shards": 4, "queries_per_shard": 51, "contexts_per_shard": 306,
            "unique_actual_images": len(pins), "model_inference_performed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/gca_development")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output), indent=2))


if __name__ == "__main__": main()
