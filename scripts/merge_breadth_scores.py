#!/usr/bin/env python3
"""Strictly merge original-only extension scores with journal/logit alignment."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import run_breadth_verifier as collector
from prepare_breadth_scoring import ROOT, by_id, json_bytes, jsonl_bytes, read_rows, sha256, write_new_files


def merge(plan_path: Path, protocol: Path, protocol_hash: str, output: Path) -> dict:
    plan = json.loads(plan_path.read_text())
    required = [plan_path, Path(collector.__file__), Path(collector.frozen.__file__), Path(__file__)]
    required.extend(Path(s["inputs"]) for s in plan["shards"])
    collector.verify_protocol(protocol, protocol_hash, required)
    merged, shard_reports, groups, common_profile = {}, [], {}, None
    for entry in sorted(plan["shards"], key=lambda x: x["shard_id"]):
        _, actual_entry, inputs = collector.load_records(plan_path, entry["shard_id"])
        if actual_entry != entry:
            raise ValueError("Shard entry changed during collection")
        source = by_id(inputs)
        cache_path = Path(entry["model_scores"])
        paths = {suffix: cache_path.with_suffix(cache_path.suffix + suffix)
                 for suffix in (".provenance.json", ".judgments.jsonl", ".batches.jsonl", ".summary.json")}
        saved = by_id(read_rows(cache_path))
        if set(saved) != set(source):
            raise ValueError("Score cache query coverage differs from intended input shard")
        provenance = json.loads(paths[".provenance.json"].read_text())
        config = provenance["configuration"]
        fp = provenance["run_fingerprint"]
        if collector.frozen.fingerprint(config) != fp:
            raise ValueError("Run fingerprint differs from inference configuration")
        if (config["input_sha256"] != entry["inputs_sha256"]
                or config["plan_sha256"] != sha256(plan_path)
                or config["protocol_sha256"] != protocol_hash
                or config["script_sha256"] != sha256(Path(collector.__file__))
                or config["frozen_collector_sha256"] != sha256(Path(collector.frozen.__file__))
                or config.get("generation_used") is not False):
            raise ValueError("Collector provenance does not match frozen inputs/protocol/source")
        baseline = json.loads(Path(entry["baseline_score_provenance"]).read_text())["configuration"]
        profile = {k: config[k] for k in collector.PROFILE_FIELDS}
        if profile != {k: baseline[k] for k in collector.PROFILE_FIELDS}:
            raise ValueError("Inference profile differs from reused baseline scores")
        if common_profile is None:
            common_profile = profile
        elif common_profile != profile:
            raise ValueError("Inference profile differs between new shards")
        journal = collector.frozen.load_journal(paths[".judgments.jsonl"], fp, False)
        keys = collector.expected_keys(inputs)
        if set(journal) != keys or len(journal) != entry["expected_new_judgments"]:
            raise ValueError("Journal must cover every intended candidate exactly once under original view0")
        masses = []
        for row in journal.values():
            result = row["result"]
            if result.get("label_token_ids") != {"True": 2514, "False": 4049}:
                raise ValueError("Answer token IDs differ from the original verifier")
            if (result.get("scoring_position") != "first answer token after generation prefix"
                    or result.get("top_logprobs_truncation") is not False):
                raise ValueError("Answer logits are not full first-token logits")
            if not all(math.isfinite(result[k]) for k in ("score", "true_logit", "false_logit",
                                                         "true_logprob", "false_logprob")):
                raise ValueError("Nonfinite score or answer support")
            masses.append(math.exp(result["true_logprob"]) + math.exp(result["false_logprob"]))
        for qid, row in saved.items():
            original = source[qid]
            for key in ("query_id", "intent_id", "reference_group", "component_id", "candidate_ids",
                        "candidate_ranks", "positives", "negatives"):
                if row[key] != original[key]:
                    raise ValueError(f"Score cache changed immutable input field: {key}")
            if row["run_fingerprint"] != fp or len(row["scores"]) != plan["new_candidates_per_input"]:
                raise ValueError("Score cache fingerprint or candidate count mismatch")
            for cid, score in zip(row["candidate_ids"], row["scores"]):
                if score != journal[qid, cid, 0]["result"]["score"]:
                    raise ValueError("Cache score differs from corresponding recorded logits")
            if qid in merged:
                raise ValueError("Query appears in multiple shards")
            group = row["reference_group"]
            if group in groups and groups[group] != entry["shard_id"]:
                raise ValueError("Reference component split between workers")
            groups[group] = entry["shard_id"]
            merged[qid] = row
        batches = read_rows(paths[".batches.jsonl"])
        if any(b.get("run_fingerprint") != fp for b in batches):
            raise ValueError("Batch statistics contain another configuration")
        if sum(b["batch_size"] for b in batches) != len(journal):
            raise ValueError("Batch statistics do not account for every physical judgment")
        summary = json.loads(paths[".summary.json"].read_text())
        if (summary.get("event") != "complete" or summary.get("run_fingerprint") != fp
                or summary.get("successful_judgments") != len(journal)
                or summary.get("complete_inputs") != len(inputs)):
            raise ValueError("Worker summary does not establish successful completion")
        shard_reports.append({
            "shard_id": entry["shard_id"], "run_fingerprint": fp,
            "slurm_job_id": provenance.get("slurm_job_id"), "inputs": len(inputs),
            "judgments": len(journal), "model_scores_sha256": sha256(cache_path),
            "journal_sha256": sha256(paths[".judgments.jsonl"]),
            "provenance_sha256": sha256(paths[".provenance.json"]),
            "batch_stats_sha256": sha256(paths[".batches.jsonl"]),
            "summary_sha256": sha256(paths[".summary.json"]),
            "gpu_forward_seconds": sum(b["gpu_forward_seconds"] for b in batches),
            "preprocessing_seconds": sum(b["preprocessing_seconds"] for b in batches),
            "worker_wall_seconds": summary["wall_seconds"],
            "peak_memory_allocated_bytes": max(b["peak_memory_allocated_bytes"] for b in batches),
            "answer_label_mass_mean": sum(masses) / len(masses),
            "answer_label_mass_min": min(masses),
        })
    if len(merged) != plan["input_count"] or sum(s["judgments"] for s in shard_reports) != plan["expected_new_judgments"]:
        raise ValueError("Merged outputs do not cover full intended cohort")
    rows = [merged[qid] for qid in sorted(merged)]
    content = jsonl_bytes(rows)
    import hashlib
    report = {
        "study": plan["study"], "split": plan["split"], "heldout_inputs_used": False,
        "input_count": len(merged), "reference_component_count": len(groups),
        "actual_judgment_count": sum(s["judgments"] for s in shard_reports),
        "protocol_sha256": protocol_hash, "shards_plan_sha256": sha256(plan_path),
        "merge_script_sha256": sha256(Path(__file__)),
        "merged_cache_sha256": hashlib.sha256(content).hexdigest(),
        "inference_profile": common_profile,
        "gpu_forward_seconds": sum(s["gpu_forward_seconds"] for s in shard_reports),
        "preprocessing_seconds": sum(s["preprocessing_seconds"] for s in shard_reports),
        "max_worker_wall_seconds": max(s["worker_wall_seconds"] for s in shard_reports),
        "sum_worker_wall_seconds": sum(s["worker_wall_seconds"] for s in shard_reports),
        "peak_memory_allocated_bytes": max(s["peak_memory_allocated_bytes"] for s in shard_reports),
        "shards": shard_reports,
        "generation_used": False,
        "baseline_top20_scores_reused": plan.get("baseline_top20_scores_reused", False),
    }
    write_new_files({output: content,
                     output.with_suffix(output.suffix + ".provenance.json"): json_bytes(report)})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "results/breadth_development/shards/shards.json")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/breadth_development/novel_scores.jsonl")
    args = parser.parse_args()
    result = merge(args.plan, args.protocol, args.protocol_sha256, args.output)
    print(json.dumps({k: result[k] for k in ("input_count", "actual_judgment_count", "merged_cache_sha256",
                                            "gpu_forward_seconds", "max_worker_wall_seconds")}, indent=2))


if __name__ == "__main__":
    main()
