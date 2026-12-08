#!/usr/bin/env python3
"""Collect one frozen51-query/306-context full-development GCA shard.

Only the new IO/collection orchestration differs from the pilot. The actual
controller, ten-image scorer, prompt, model initializer and profile are reused.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gca_development_io as io
from gca_verifier import SetwiseQwen, frozen


def materialize(output, contexts, journal):
    records = [journal[io.key(r)] for r in contexts if io.key(r) in journal]
    frozen.atomic_jsonl(output, records)
    frozen.atomic_jsonl(io.companion(output, ".batches.jsonl"), [r["batch_stats"] for r in records])


def execute(args):
    _, manifest, prompt, contexts, images = io.validate_inputs(args)
    central = io.read(Path(manifest["central_directory"]) / "manifest.json")
    shard = central["shards"][manifest["shard_id"]]
    if args.output.resolve() != Path(shard["cache_path"]).resolve():
        raise ValueError("Output must be the exact cache path frozen for this shard")
    if args.validate_only:
        print(json.dumps({"validated": True, "shard_id": manifest["shard_id"], "queries": 51,
                          "planned_contexts": 306, "image_presentations": 3060,
                          "unique_actual_images": len(images), "model_inference_performed": False}, indent=2))
        return 0
    profile = io.read(io.PILOT / "setwise_scores.jsonl.provenance.json")["configuration"]
    config = {
        "model_id": args.model_id, "model_path": str(args.model_path.resolve()), "model_revision": args.revision,
        "dtype": "bfloat16", "attention_implementation": "sdpa", "seed": args.seed,
        "min_pixels": args.min_pixels, "max_pixels": args.max_pixels, "batch_size": args.batch_size,
        "max_input_tokens": args.max_input_tokens,
        "model_files": {p.name: {"bytes": p.stat().st_size} for p in args.model_path.iterdir() if p.is_file()},
        "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "Pillow")},
        "protocol_sha256": args.protocol_sha256, "manifest_sha256": io.sha(args.manifest),
        "inputs_sha256": io.sha(args.inputs), "prompt_sha256": io.sha(args.prompt),
        "central_manifest_sha256": io.sha(Path(manifest["central_directory"]) / "manifest.json"),
        "system_prompt": prompt["system_prompt"], "labels": prompt["labels"], "min_label_mass": prompt["min_label_mass"],
        "format_guard_requires_allowed_global_greedy": True,
        "script_sha256": io.sha(Path(__file__)), "shared_io_sha256": io.sha(Path(io.__file__)),
        "scorer_sha256": io.sha(Path(io.scorer.__file__)), "frozen_loader_sha256": io.sha(Path(frozen.__file__)),
        "images": images, "images_per_context": 10, "new_pointwise_scoring_used": False,
        "shard_id": manifest["shard_id"], "query_count": 51, "expected_contexts": 306,
        "logical_reused_pointwise_judgments": 51 * 20, "confirmatory_performance_claim": False,
    }
    if any(config.get(k) != profile[k] for k in io.PROFILE_FIELDS):
        raise ValueError("Frozen pilot model/scorer/prompt/runtime profile differs")
    run = frozen.fingerprint(config)
    output = args.output.resolve(); output.parent.mkdir(parents=True, exist_ok=True)
    lock = io.companion(output, ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    provenance_path = io.companion(output, ".provenance.json")
    if provenance_path.exists():
        provenance = io.read(provenance_path)
        if provenance["configuration"] != config or provenance["run_fingerprint"] != run:
            raise ValueError("Existing source run differs from the frozen configuration")
        if not args.resume:
            raise ValueError("Existing source run requires explicit --resume after inspecting failure evidence")
    else:
        if args.resume: raise ValueError("Cannot resume a source without original provenance")
        if any(io.companion(output, s).exists() for s in ("", ".judgments.jsonl", ".batches.jsonl", ".processes.jsonl", ".summary.json")):
            raise ValueError("Orphan collection artifacts have no source provenance")
        provenance = {"configuration": config, "run_fingerprint": run,
            "started_utc": datetime.now(timezone.utc).isoformat(), "hostname": os.uname().nodename,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    journal = io.load_journal(io.companion(output, ".judgments.jsonl"), run, contexts)
    materialize(output, contexts, journal)  # Reconstruct only derived caches from atomic actual rows.
    pending = contexts[len(journal):]
    if not pending:
        print(json.dumps({"event": "already_complete", "contexts": len(journal), "new_inference": False}))
        return 0
    process_path = io.companion(output, ".processes.jsonl")
    prior_processes = io.rows(process_path) if process_path.exists() else []
    process_id = uuid.uuid4().hex
    resumed = bool(journal) or bool(prior_processes)
    common = {"process_id": process_id, "run_fingerprint": run,
              "hostname": os.uname().nodename, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "shard_id": manifest["shard_id"]}
    started = time.monotonic()
    frozen.append_jsonl(process_path, {**common, "event": "start", "utc": datetime.now(timezone.utc).isoformat(),
                                     "contexts_already_complete": len(journal), "pending_contexts": len(pending)})
    args.rewrite_system = frozen.REWRITE_SYSTEM  # Compatibility only; the scorer does no generation.
    model = None
    try:
        model = SetwiseQwen(args, prompt)
        provenance["runtime"] = model.runtime
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
        frozen.append_jsonl(process_path, {**common, "event": "model_loaded", "runtime": model.runtime,
                                         "utc": datetime.now(timezone.utc).isoformat()})
        print(json.dumps({"event": "model_loaded", **model.runtime}), flush=True)
        initial_count = len(journal)
        for offset, item in enumerate(pending, initial_count):
            attempt_started = time.monotonic()
            try:
                results, stats = model.score_setwise_batch([item])
                if len(results) != 1: raise ValueError("A real context must produce exactly one actual result")
            except Exception as exc:
                frozen.append_jsonl(io.companion(output, ".failures.jsonl"), {**common,
                    "phase": "setwise_collection", "context_key": list(io.key(item)),
                    "error_type": type(exc).__name__, "error": str(exc),
                    "attempt_wall_seconds": time.monotonic() - attempt_started,
                    "peak_memory_allocated_bytes": model.torch.cuda.max_memory_allocated(),
                    "peak_memory_reserved_bytes": model.torch.cuda.max_memory_reserved()})
                raise
            batch = {**stats, "context_key": list(io.key(item)), "run_fingerprint": run,
                     "batch_offset": offset, "process_id": process_id}
            record = {**item, "run_fingerprint": run, "input_fingerprint": frozen.fingerprint(item),
                      "result": results[0], "batch_stats": batch}
            io.check_record(record, item, run)
            # The one durable append contains BOTH actual model evidence and its measured batch cost.
            frozen.append_jsonl(io.companion(output, ".judgments.jsonl"), record)
            journal[io.key(item)] = record
            materialize(output, contexts, journal)
            progress = {"event": "setwise_batch_complete", "successful_contexts": len(journal),
                        "expected_contexts": len(contexts), "elapsed_seconds": time.monotonic() - started}
            io.companion(output, ".summary.json").write_text(json.dumps(progress, indent=2) + "\n")
            print(json.dumps(progress), flush=True)
    except Exception as exc:
        if model is None:
            frozen.append_jsonl(io.companion(output, ".failures.jsonl"), {**common, "phase": "model_initialization",
                "error_type": type(exc).__name__, "error": str(exc), "attempt_wall_seconds": time.monotonic() - started})
        frozen.append_jsonl(process_path, {**common, "event": "failed", "utc": datetime.now(timezone.utc).isoformat(),
            "wall_seconds": time.monotonic() - started, "error_type": type(exc).__name__, "error": str(exc)})
        raise
    wall = time.monotonic() - started
    frozen.append_jsonl(process_path, {**common, "event": "complete", "utc": datetime.now(timezone.utc).isoformat(),
                                     "wall_seconds": wall, "new_contexts": len(pending)})
    if len(journal) != len(contexts): raise ValueError("Source run ended without all306 real observations")
    summary = {"event": "complete", "selected_queries": 51, "successful_contexts": len(journal),
        "expected_contexts": len(contexts), "actual_new_image_slots": len(journal) * 10,
        "new_contexts_this_process": len(pending), "wall_seconds": wall,
        "resumed_before_this_process": resumed, "run_fingerprint": run, "model_runtime": model.runtime,
        "wall_seconds_scope": "Final process model-construction/collection interval; all process intervals remain in append-only processes ledger",
        "logical_reused_pointwise_judgments": 51 * 20, "confirmatory_AP_claim": False,
        "label_counts": dict(Counter(r["result"]["label"] for r in journal.values())),
        "answer_format_guard_failures": sum(not r["result"]["format_guard_passed"] for r in journal.values()),
        "invalid_global_greedy_tokens": sum(not r["result"]["greedy_is_allowed"] for r in journal.values())}
    io.companion(output, ".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "manifest", "protocol", "output", "model-path"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--protocol-sha256", required=True)
    p.add_argument("--prompt", type=Path, default=io.PROMPT)
    p.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--revision", default="cc594898137f460bfe9f0759e9844b3ce807cfb5")
    p.add_argument("--seed", type=int, default=586)
    p.add_argument("--min-pixels", type=int, default=200704)
    p.add_argument("--max-pixels", type=int, default=401408)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-input-tokens", type=int, default=8192)
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if (args.batch_size, args.max_input_tokens, args.min_pixels, args.max_pixels, args.seed) != (1,8192,200704,401408,586):
        raise ValueError("Only unchanged frozen GCA execution settings are allowed")
    return execute(args)


if __name__ == "__main__": main()
