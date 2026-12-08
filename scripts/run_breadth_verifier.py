#!/usr/bin/env python3
"""Score ONLY ranks21--50 with original text using the frozen verifier class.

Requires the locally frozen development protocol. No rewrites are generated or
scored. Output scores are scalar lists, not the legacy20x3 replay-cache format.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time

import run_local_verifier as frozen
from prepare_breadth_scoring import ROOT, by_id, read_rows, sha256


PROFILE_FIELDS = ("model_id", "model_path", "model_revision", "system_prompt", "dtype",
                  "attention_implementation", "min_pixels", "max_pixels", "batch_size",
                  "seed", "model_files", "packages")


def verify_protocol(path: Path, expected_hash: str, required: list[Path]) -> dict:
    if sha256(path) != expected_hash:
        raise ValueError("Frozen breadth protocol hash mismatch")
    protocol = json.loads(path.read_text())
    artifacts = protocol.get("source_artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("Protocol must bind source_artifacts path/sha256 records")
    bound = set()
    for artifact in artifacts:
        p = Path(artifact["path"])
        p = p.resolve() if p.is_absolute() else (ROOT / p).resolve()
        if p in bound or sha256(p) != artifact["sha256"]:
            raise ValueError(f"Duplicate or changed frozen protocol artifact: {p}")
        bound.add(p)
    if not {p.resolve() for p in required} <= bound:
        raise ValueError("Protocol must bind collector, frozen verifier, plan, and this input shard")
    return protocol


def load_records(plan_path: Path, shard_id: int) -> tuple[dict, dict, list[dict]]:
    plan = json.loads(plan_path.read_text())
    count = plan.get("new_candidates_per_input")
    total = plan.get("input_count")
    rank_start, rank_end = plan.get("candidate_rank_start"), plan.get("candidate_rank_end")
    if (plan.get("split") not in ("development", "fresh_external")
            or plan.get("heldout_inputs_used") is not False
            or not isinstance(count, int) or count < 1
            or not isinstance(total, int) or total < 1
            or not isinstance(rank_start, int) or rank_start < 1
            or rank_end != rank_start + count - 1
            or plan.get("expected_new_judgments") != total * count
            or plan.get("views_per_candidate") != 1):
        raise ValueError("Plan is not a frozen original-only development/fresh-external study")
    if plan["split"] == "development" and (total != 216 or count != 30 or rank_start != 21):
        raise ValueError("Development collection must extend all216 original top20 lists to50")
    for source in plan["source_artifacts"]:
        if sha256(Path(source["path"])) != source["sha256"]:
            raise ValueError("A frozen breadth/baseline source changed")
    matches = [s for s in plan["shards"] if s["shard_id"] == shard_id]
    if len(matches) != 1:
        raise ValueError("Shard ID missing or duplicate")
    entry = matches[0]
    path = Path(entry["inputs"])
    if sha256(path) != entry["inputs_sha256"]:
        raise ValueError("Input shard changed after preparation")
    records = read_rows(path)
    mapping = by_id(records)
    if (len(records) != entry["input_count"] or set(mapping) != set(entry["query_ids"])
            or entry["expected_new_judgments"] != len(records) * count):
        raise ValueError("Require exactly the expected input IDs and judgment count")
    for item in records:
        candidates = item["candidate_ids"]
        parent = item["parent_top20_candidate_ids"]
        if (item["split"] != plan["split"] or item["restricted_gallery"] is not False
                or item["score_view_count"] != 1 or "rewrites" in item
                or len(candidates) != count or len(set(candidates)) != count
                or len(parent) != rank_start - 1 or len(set(parent)) != rank_start - 1
                or set(parent).intersection(candidates)
                or item["candidate_ranks"] != list(range(rank_start, rank_end + 1))
                or item["reference_signature"] in set(candidates + parent)
                or set(item["candidate_images"]) != set(candidates)
                or not isinstance(item["instruction"], str) or not item["instruction"].strip()):
            raise ValueError(f"Invalid original-only frozen candidate input: {item['query_id']}")
        reference = frozen.local_image(item["reference_image"], path.parent)
        images = {cid: frozen.local_image(item["candidate_images"][cid], path.parent) for cid in candidates}
        item["_reference"] = reference
        item["_candidates"] = images
    provenance_path = Path(entry["baseline_score_provenance"])
    if sha256(provenance_path) != entry["baseline_score_provenance_sha256"]:
        raise ValueError("Baseline inference provenance changed")
    return plan, entry, records


def image_records(records: list[dict]) -> dict:
    return frozen.image_manifest([
        {"reference": item["_reference"], "candidates": item["_candidates"]} for item in records
    ])


def configuration(args, entry: dict, images: dict) -> dict:
    baseline = json.loads(Path(entry["baseline_score_provenance"]).read_text())["configuration"]
    profile = {
        "model_id": args.model_id, "model_path": str(args.model_path.resolve()),
        "model_revision": args.revision, "system_prompt": frozen.SYSTEM_PROMPT,
        "dtype": "bfloat16", "attention_implementation": "sdpa",
        "min_pixels": args.min_pixels, "max_pixels": args.max_pixels,
        "batch_size": args.batch_size, "seed": args.seed,
        "model_files": {p.name: {"bytes": p.stat().st_size} for p in args.model_path.iterdir() if p.is_file()},
        "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "Pillow")},
    }
    if any(profile[k] != baseline.get(k) for k in PROFILE_FIELDS):
        bad = [k for k in PROFILE_FIELDS if profile[k] != baseline.get(k)]
        raise ValueError(f"New verifier profile differs from reused baseline scores: {bad}")
    imported_hash = sha256(Path(frozen.__file__))
    if imported_hash != baseline["script_sha256"]:
        raise ValueError("Imported frozen verifier differs from original development collector")
    return {
        **profile, "mode": "original_only_new_candidates", "views_per_candidate": 1,
        "input_sha256": entry["inputs_sha256"], "plan_sha256": sha256(args.plan),
        "protocol_sha256": args.protocol_sha256,
        "script_sha256": sha256(Path(__file__)), "frozen_collector_sha256": imported_hash,
        "baseline_score_provenance_sha256": entry["baseline_score_provenance_sha256"],
        "images": images, "generation_used": False,
    }


def expected_keys(records: list[dict]) -> set[tuple[str, str, int]]:
    return {(r["query_id"], cid, 0) for r in records for cid in r["candidate_ids"]}


def save_cache(records: list[dict], journal: dict, output: Path, run_fingerprint: str) -> int:
    rows = []
    for record in records:
        qid = record["query_id"]
        if not all((qid, cid, 0) in journal for cid in record["candidate_ids"]):
            continue
        row = {key: record[key] for key in ("query_id", "intent_id", "reference_group",
               "component_id", "candidate_ids", "candidate_ranks", "positives", "negatives")}
        row["scores"] = [journal[qid, cid, 0]["result"]["score"] for cid in record["candidate_ids"]]
        row["run_fingerprint"] = run_fingerprint
        rows.append(row)
    frozen.atomic_jsonl(output, rows)
    return len(rows)


def execute(args) -> int:
    plan, entry, records = load_records(args.plan, args.shard_id)
    verify_protocol(args.protocol, args.protocol_sha256,
                    [args.plan, Path(entry["inputs"]), Path(__file__), Path(frozen.__file__)])
    output = Path(entry["model_scores"])
    output.parent.mkdir(parents=True, exist_ok=True)
    # Prevent independent collector processes from sharing a mutable journal.
    lock = output.with_suffix(output.suffix + ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise ValueError("Another collector holds this shard's output lock") from exc
    config = configuration(args, entry, image_records(records))
    run_fingerprint = frozen.fingerprint(config)
    provenance_path = output.with_suffix(output.suffix + ".provenance.json")
    journal_path = output.with_suffix(output.suffix + ".judgments.jsonl")
    stats_path = output.with_suffix(output.suffix + ".batches.jsonl")
    failure_path = output.with_suffix(output.suffix + ".failures.jsonl")
    summary_path = output.with_suffix(output.suffix + ".summary.json")
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        if provenance.get("run_fingerprint") != run_fingerprint:
            raise ValueError("Output provenance conflicts with this configuration")
    else:
        if output.exists() or journal_path.exists() or stats_path.exists():
            raise ValueError("Existing output lacks provenance; refusing unsafe resume")
        provenance = {"run_fingerprint": run_fingerprint, "configuration": config,
                      "hostname": os.uname().nodename, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                      "started_utc": datetime.now(timezone.utc).isoformat()}
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    journal = frozen.load_journal(journal_path, run_fingerprint, False)
    keys = expected_keys(records)
    expected_count = entry["expected_new_judgments"]
    input_count = entry["input_count"]
    if not set(journal) <= keys or len(keys) != expected_count:
        raise ValueError("Journal contains an unexpected query/candidate/view key")
    pending = [
        {"query_id": r["query_id"], "candidate_id": cid, "view_index": 0,
         "instruction": r["instruction"], "reference": r["_reference"], "candidate": r["_candidates"][cid]}
        for r in records for cid in r["candidate_ids"] if (r["query_id"], cid, 0) not in journal
    ]
    if not pending:
        if save_cache(records, journal, output, run_fingerprint) != input_count:
            raise ValueError("Journal claims completion but not all intended queries are complete")
        print(json.dumps({"event": "already_complete", "successful_judgments": len(journal)}), flush=True)
        return 0
    started = time.monotonic()
    args.rewrite_system = frozen.REWRITE_SYSTEM  # Constructor compatibility; never generated or scored.
    model = frozen.LocalQwen(args)
    provenance["runtime"] = model.runtime
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"event": "model_loaded", **model.runtime}), flush=True)
    for offset in range(0, len(pending), args.batch_size):
        batch = pending[offset:offset + args.batch_size]
        try:
            results, stats = model.score_batch(batch)
        except Exception as exc:
            frozen.append_jsonl(failure_path, {
                "run_fingerprint": run_fingerprint,
                "batch_keys": [[r["query_id"], r["candidate_id"], 0] for r in batch],
                "error_type": type(exc).__name__, "error": str(exc),
            })
            raise
        if len(results) != len(batch):
            raise ValueError("Model result count differs from submitted judgment count")
        for judgment, result in zip(batch, results):
            score = result["score"]
            if (not math.isfinite(score) or not 0 <= score <= 1
                    or not math.isclose(score, frozen.normalized_binary_score(
                        result["true_logit"], result["false_logit"]), rel_tol=1e-12, abs_tol=1e-12)):
                raise ValueError("Invalid model score or logit mismatch")
            row = {"run_fingerprint": run_fingerprint,
                   **{k: judgment[k] for k in ("query_id", "candidate_id", "view_index")},
                   "result": result}
            key = row["query_id"], row["candidate_id"], 0
            if key in journal:
                raise ValueError("Duplicate journal key during scoring")
            frozen.append_jsonl(journal_path, row)
            journal[key] = row
        frozen.append_jsonl(stats_path, {"run_fingerprint": run_fingerprint, "batch_offset": offset, **stats})
        complete = save_cache(records, journal, output, run_fingerprint)
        summary = {"event": "score_batch_complete", "successful_judgments": len(journal),
                   "expected_judgments": expected_count, "complete_inputs": complete,
                   "last_batch": stats, "elapsed_seconds": time.monotonic() - started,
                   "run_fingerprint": run_fingerprint}
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
    if set(journal) != keys or save_cache(records, journal, output, run_fingerprint) != input_count:
        raise ValueError("Collector ended without exact expected query/candidate coverage")
    summary = {"event": "complete", "mode": "original_only_new_candidates", "successful_judgments": expected_count,
               "expected_judgments": expected_count, "new_judgments": len(pending), "complete_inputs": input_count,
               "wall_seconds": time.monotonic() - started, "run_fingerprint": run_fingerprint,
               "model_runtime": model.runtime, "generation_used": False, "output": str(output)}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "results/breadth_development/shards/shards.json")
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--revision", default="cc594898137f460bfe9f0759e9844b3ce807cfb5")
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=401408)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=586)
    args = parser.parse_args()
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
