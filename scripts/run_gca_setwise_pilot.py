#!/usr/bin/env python3
"""Collect the separately frozen72-context GCA development runtime probe.

Only actual ten-image joint observations are new evidence. Existing original20
pointwise scores define incumbent positions; no challenger pointwise scores are
consulted. Ranking metrics belong to the separate frozen analyzer.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gca_verifier import (CANDIDATE_LABELS, LABELS, ORDERS, SetwiseQwen,
                          answer_token_ids, candidate_order, frozen, messages, validate_result)
import gca_verifier
import grouped_setwise_admission as controller

KEY_FIELDS = ("query_id", "group_id", "order")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def keyed(items):
    result = {}
    for item in items:
        if item["query_id"] in result:
            raise ValueError("Duplicate source query ID")
        result[item["query_id"]] = item
    return result


def key(item):
    return tuple(item[field] for field in KEY_FIELDS)


def verify_sources(protocol_path, expected, required):
    if sha(protocol_path) != expected:
        raise ValueError("Frozen GCA protocol hash mismatch")
    protocol = json.loads(protocol_path.read_text())
    bound = set()
    for item in protocol.get("source_artifacts", []):
        p = Path(item["path"])
        p = p.resolve() if p.is_absolute() else (ROOT / p).resolve()
        if p in bound or sha(p) != item["sha256"]:
            raise ValueError(f"Duplicate or changed GCA source: {p}")
        bound.add(p)
    if not {Path(p).resolve() for p in required} <= bound:
        raise ValueError("GCA protocol omits required collector/prompt/input/controller sources")
    return protocol


def validate_inputs(args):
    required = [Path(__file__), Path(gca_verifier.__file__), Path(controller.__file__),
                Path(frozen.__file__), args.manifest, args.inputs, args.prompt,
                ROOT / "results/development_full/model_scores.jsonl",
                ROOT / "results/breadth_development/coverage/top100_manifest.jsonl",
                ROOT / "results/full_gallery/full_gallery_manifest.jsonl"]
    protocol = verify_sources(args.protocol, args.protocol_sha256, required)
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("split") != "development" or manifest.get("selection_seed") != "aca-smoke-v1":
        raise ValueError("Only the same fixed hash-selected development families are allowed")
    for item in manifest.get("source_artifacts", []):
        p = Path(item["path"])
        p = p if p.is_absolute() else ROOT / p
        if sha(p) != item["sha256"]:
            raise ValueError("GCA manifest ancestry changed")
    original = keyed(rows(ROOT / "results/development_full/model_scores.jsonl"))
    source = keyed(rows(ROOT / "results/breadth_development/coverage/top100_manifest.jsonl"))
    families = sorted({r["intent_id"] for r in original.values()},
                      key=lambda name: (hashlib.sha256(("aca-smoke-v1:" + name).encode()).hexdigest(), name))[:2]
    selected = {qid for qid, r in original.items() if r["intent_id"] in families}
    if (len(selected) != 12 or set(manifest.get("query_ids", [])) != selected
            or set(manifest.get("selected_intent_ids", [])) != set(families)):
        raise ValueError("Require all six inputs of the same two original hash-selected families")
    plans = keyed(manifest["queries"])
    if set(plans) != selected:
        raise ValueError("GCA plans omit selected inputs")
    prompt = json.loads(args.prompt.read_text())
    if tuple(prompt["labels"]) != LABELS or prompt["min_label_mass"] != .9:
        raise ValueError("Require the fixed ten labels and full-vocabulary format mass guard0.90")
    expected = {}
    for qid, plan in plans.items():
        old, q = original[qid], source[qid]
        candidates = q["candidate_ids"][:44]
        if len(candidates) != 44 or candidates[:20] != old["candidate_ids"]:
            raise ValueError("Original20 incumbents or fixed retrieval21–44 challengers changed")
        actual = controller.make_plan(qid, candidates, [s[0] for s in old["scores"]], controller.GCAConfig())
        if any(plan.get(k) != v for k, v in actual.to_mapping().items()):
            raise ValueError("Manifest does not reproduce the frozen GCA controller plan")
        for group in actual.to_mapping()["groups"]:
            for order in ORDERS:
                context = controller.expected_context(actual, group["group_id"], order)
                identity = key(context)
                if identity in expected:
                    raise ValueError("Duplicate planned group/order context")
                expected[identity] = context
    contexts = rows(args.inputs)
    if (len(expected) != 72 or len(contexts) != 72 or len({key(r) for r in contexts}) != 72
            or {key(r) for r in contexts} != set(expected)
            or manifest.get("expected_judgments") != 72):
        raise ValueError("Require exactly72 actual contexts:12 inputs ×3groups ×2orders")
    for item in contexts:
        if {"result", "run_fingerprint", "input_fingerprint"} & set(item):
            raise ValueError("Source context uses reserved journal fields")
        exp, q = expected[key(item)], source[item["query_id"]]
        if any(item.get(k) != v for k, v in exp.items()):
            raise ValueError("Actual group/order context differs from its frozen controller plan")
        if (item["intent_id"] != q["intent_id"] or item["reference_group"] != q["reference_group"]
                or item["reference_signature"] != q["reference_signature"]
                or item["instruction"] != q["instruction"] or item["reference_image"] != q["reference_image"]
                or item["candidate_images"] != {cid: q["candidate_images"][cid] for cid in item["candidate_order"]}):
            raise ValueError("Context changed the actual original instruction, reference or candidate images")
        candidates = candidate_order(item)
        for path in [Path(item["reference_image"]), *(p for _, p in candidates)]:
            if not path.is_absolute() or not path.is_file():
                raise ValueError("GCA needs actual absolute staged image paths")
    image_records = frozen.image_manifest([
        {"reference": Path(r["reference_image"]),
         "candidates": {cid: Path(path) for cid, path in r["candidate_images"].items()}}
        for r in contexts])
    gallery = {str(Path(r["image_path"]).resolve()): r
               for r in rows(ROOT / "results/full_gallery/full_gallery_manifest.jsonl") if r.get("decoded")}
    for path, record in image_records.items():
        if path not in gallery or record["sha256"] != gallery[path]["sha256"]:
            raise ValueError("An actual ten-image input differs from its pinned gallery bytes")
    return protocol, manifest, prompt, contexts, image_records


def load_journal(path, fingerprint, intended, min_mass):
    result = {}
    if not path.exists():
        return result
    data = path.read_text()
    if data and not data.endswith("\n"):
        raise ValueError("Incomplete journal tail; preserve and repair explicitly before resuming")
    for line in data.splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        identity = key(record)
        if identity in result or identity not in intended or record.get("run_fingerprint") != fingerprint:
            raise ValueError("Duplicate, unplanned or foreign GCA journal entry")
        expected = intended[identity]
        if (record.get("input_fingerprint") != frozen.fingerprint(expected)
                or any(record.get(k) != v for k, v in expected.items())):
            raise ValueError("Journal entry changed actual original input content")
        validate_result(record["result"], min_mass)
        if record["result"]["candidate_label_map"] != dict(zip(CANDIDATE_LABELS, (cid for cid, _ in candidate_order(expected)))):
            raise ValueError("Actual A–I image identity mapping changed")
        result[identity] = record
    return result


def execute(args):
    _, manifest, prompt, contexts, image_records = validate_inputs(args)
    if args.validate_only:
        print(json.dumps({"validated": True, "selected_queries": 12, "planned_contexts": len(contexts),
                          "image_slots": 10 * len(contexts), "model_inference_performed": False}, indent=2))
        return 0
    if args.check_tokenizer_only:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True,
                                                  min_pixels=args.min_pixels, max_pixels=args.max_pixels, use_fast=False)
        ids = {}
        for context in contexts:
            text = processor.apply_chat_template(messages(context, prompt), tokenize=False, add_generation_prompt=True)
            actual = answer_token_ids(processor.tokenizer, text)
            if ids and actual != ids:
                raise ValueError("Token IDs differ between actual answer boundaries")
            ids = actual
        print(json.dumps({"tokenizer_checked": True, "label_token_ids": ids,
                          "actual_prompt_boundaries_checked": len(contexts), "model_inference_performed": False}, indent=2))
        return 0
    baseline = json.loads((ROOT / "results/development_full/shards/shard_0/model_scores.jsonl.provenance.json").read_text())["configuration"]
    config = {
        "model_id": args.model_id, "model_path": str(args.model_path.resolve()), "model_revision": args.revision,
        "dtype": "bfloat16", "attention_implementation": "sdpa", "seed": args.seed,
        "min_pixels": args.min_pixels, "max_pixels": args.max_pixels, "batch_size": args.batch_size,
        "max_input_tokens": args.max_input_tokens,
        "model_files": {p.name: {"bytes": p.stat().st_size} for p in args.model_path.iterdir() if p.is_file()},
        "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "Pillow")},
        "protocol_sha256": args.protocol_sha256, "manifest_sha256": sha(args.manifest),
        "inputs_sha256": sha(args.inputs), "prompt_sha256": sha(args.prompt),
        "system_prompt": prompt["system_prompt"], "labels": prompt["labels"], "min_label_mass": prompt["min_label_mass"],
        "format_guard_requires_allowed_global_greedy": True,
        "script_sha256": sha(Path(__file__)), "scorer_sha256": sha(Path(gca_verifier.__file__)),
        "frozen_loader_sha256": sha(Path(frozen.__file__)), "images": image_records,
        "images_per_context": 10, "new_pointwise_scoring_used": False,
        "logical_reused_pointwise_judgments": 12 * 20, "confirmatory_performance_claim": False,
    }
    for field in ("model_id", "model_path", "model_revision", "dtype", "attention_implementation",
                  "min_pixels", "max_pixels", "seed", "model_files", "packages"):
        if config[field] != baseline[field]:
            raise ValueError(f"Frozen model initialization profile differs: {field}")
    if config["frozen_loader_sha256"] != baseline["script_sha256"]:
        raise ValueError("Frozen Qwen initializer is not the original validated collector")
    fp = frozen.fingerprint(config)
    output = args.output.resolve(); output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_suffix(output.suffix + ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def companion(suffix): return output.with_suffix(output.suffix + suffix)
    provenance_path = companion(".provenance.json")
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        if provenance["run_fingerprint"] != fp or provenance["configuration"] != config:
            raise ValueError("Existing GCA outputs belong to another frozen configuration")
    else:
        if any(p.exists() for p in (output, companion(".judgments.jsonl"), companion(".batches.jsonl"))):
            raise ValueError("Existing output has no matching provenance")
        provenance = {"run_fingerprint": fp, "configuration": config,
                      "started_utc": datetime.now(timezone.utc).isoformat(),
                      "hostname": os.uname().nodename, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    intended = {key(r): r for r in contexts}
    journal = load_journal(companion(".judgments.jsonl"), fp, intended, prompt["min_label_mass"])
    pending = [r for r in contexts if key(r) not in journal]
    resumed = bool(journal)
    def cache(): frozen.atomic_jsonl(output, [journal[key(r)] for r in contexts if key(r) in journal])
    if not pending:
        cache()
        print(json.dumps({"event": "already_complete", "contexts": len(journal)}))
        return 0
    started = time.monotonic()
    args.rewrite_system = frozen.REWRITE_SYSTEM  # Initialization compatibility; never used for generation.
    try:
        model = SetwiseQwen(args, prompt)
    except Exception as exc:
        frozen.append_jsonl(companion(".failures.jsonl"), {"run_fingerprint": fp, "phase": "model_initialization",
            "error_type": type(exc).__name__, "error": str(exc), "attempt_wall_seconds": time.monotonic() - started})
        raise
    provenance["runtime"] = model.runtime
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"event": "model_loaded", **model.runtime}), flush=True)
    for start in range(0, len(pending), args.batch_size):
        batch = pending[start:start + args.batch_size]
        attempt_started = time.monotonic()
        try:
            results, stats = model.score_setwise_batch(batch)
            if len(results) != len(batch):
                raise ValueError("Setwise result count differs from actual input count")
        except Exception as exc:
            frozen.append_jsonl(companion(".failures.jsonl"), {"run_fingerprint": fp, "phase": "setwise_collection",
                "batch_keys": [list(key(r)) for r in batch], "error_type": type(exc).__name__, "error": str(exc),
                "attempt_wall_seconds": time.monotonic() - attempt_started,
                "peak_memory_allocated_bytes": model.torch.cuda.max_memory_allocated(),
                "peak_memory_reserved_bytes": model.torch.cuda.max_memory_reserved()})
            raise
        for item, result in zip(batch, results):
            record = {**item, "run_fingerprint": fp, "input_fingerprint": frozen.fingerprint(item), "result": result}
            frozen.append_jsonl(companion(".judgments.jsonl"), record)
            journal[key(item)] = record
        frozen.append_jsonl(companion(".batches.jsonl"), {"run_fingerprint": fp, "batch_offset": start, **stats})
        cache()
        progress = {"event": "setwise_batch_complete", "successful_contexts": len(journal),
                    "expected_contexts": len(contexts), "elapsed_seconds": time.monotonic() - started}
        companion(".summary.json").write_text(json.dumps(progress, indent=2) + "\n")
        print(json.dumps(progress), flush=True)
    if set(journal) != set(intended):
        raise ValueError("GCA probe ended with incomplete actual context coverage")
    summary = {"event": "complete", "selected_queries": 12, "successful_contexts": len(journal),
               "expected_contexts": len(contexts), "actual_new_image_slots": 10 * len(journal),
               "new_contexts_this_process": len(pending), "wall_seconds": time.monotonic() - started,
               "resumed_before_this_process": resumed,
               "wall_seconds_scope": "Final process interval from model construction through completion; excludes initial contract validation and prior-process wall on resume",
               "label_counts": dict(Counter(r["result"]["label"] for r in journal.values())),
               "answer_format_guard_failures": sum(not r["result"]["format_guard_passed"] for r in journal.values()),
               "invalid_global_greedy_tokens": sum(not r["result"]["greedy_is_allowed"] for r in journal.values()),
               "logical_reused_pointwise_judgments": 12 * 20, "confirmatory_AP_claim": False,
               "run_fingerprint": fp, "model_runtime": model.runtime}
    companion(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "manifest", "protocol", "output", "model-path"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--protocol-sha256", required=True)
    p.add_argument("--prompt", type=Path, default=ROOT / "prompts/gca_setwise_v1.json")
    p.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--revision", default="cc594898137f460bfe9f0759e9844b3ce807cfb5")
    p.add_argument("--seed", type=int, default=586)
    p.add_argument("--min-pixels", type=int, default=200704)
    p.add_argument("--max-pixels", type=int, default=401408)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-input-tokens", type=int, default=8192)
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--check-tokenizer-only", action="store_true")
    args = p.parse_args()
    if (args.batch_size != 1 or args.max_input_tokens != 8192
            or args.min_pixels != 200704 or args.max_pixels != 401408):
        raise ValueError("GCA probe requires batch1,8192-token cap,and unchanged200704–401408pixel policy")
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
