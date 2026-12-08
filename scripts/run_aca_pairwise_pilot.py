#!/usr/bin/env python3
"""Protocol-bound real DEV-only smoke collection for fixed ACA comparisons.

No AP inference or confirmation is performed. Cached original scores nominate
pairs; this process collects only actual three-image comparative judgments.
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
from aca_verifier import (CRITERIA, LABELS, ORDERS, PairwiseQwen, answer_token_ids,
                          candidate_order, frozen, messages, validate_result)
import aca_verifier
import anchored_comparative_admission as controller

KEY_FIELDS = ("query_id", "challenger_id", "incumbent_id", "criterion", "order")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def keyed(items):
    result = {}
    for item in items:
        if item["query_id"] in result:
            raise ValueError("Duplicate input query ID")
        result[item["query_id"]] = item
    return result


def key(item):
    return tuple(item[field] for field in KEY_FIELDS)


def verify_sources(protocol_path, expected, required):
    if sha(protocol_path) != expected:
        raise ValueError("Frozen pilot protocol hash mismatch")
    protocol = json.loads(protocol_path.read_text())
    bound = set()
    for item in protocol.get("source_artifacts", []):
        p = Path(item["path"])
        p = p.resolve() if p.is_absolute() else (ROOT / p).resolve()
        if p in bound or sha(p) != item["sha256"]:
            raise ValueError(f"Duplicate or changed pilot source: {p}")
        bound.add(p)
    if not {Path(p).resolve() for p in required} <= bound:
        raise ValueError("Pilot protocol omits required collector/prompt/input/controller sources")
    return protocol


def validate_inputs(args):
    required = [Path(__file__), Path(aca_verifier.__file__), Path(controller.__file__),
                Path(frozen.__file__), args.manifest, args.inputs, args.prompt,
                ROOT / "results/development_full/model_scores.jsonl",
                ROOT / "results/breadth_development/novel_scores.jsonl",
                ROOT / "results/breadth_development/coverage/top100_manifest.jsonl",
                ROOT / "results/full_gallery/full_gallery_manifest.jsonl"]
    protocol = verify_sources(args.protocol, args.protocol_sha256, required)
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("split") != "development" or manifest.get("selection_seed") != "aca-smoke-v1":
        raise ValueError("Only the fixed hash-selected DEV smoke is allowed")
    for item in manifest.get("source_artifacts", []):
        p = Path(item["path"])
        p = p if p.is_absolute() else ROOT / p
        if sha(p) != item["sha256"]:
            raise ValueError("Pilot manifest ancestry changed")
    old = keyed(rows(ROOT / "results/development_full/model_scores.jsonl"))
    new = keyed(rows(ROOT / "results/breadth_development/novel_scores.jsonl"))
    source = keyed(rows(ROOT / "results/breadth_development/coverage/top100_manifest.jsonl"))
    families = sorted({r["intent_id"] for r in old.values()},
                      key=lambda name: (hashlib.sha256(("aca-smoke-v1:" + name).encode()).hexdigest(), name))[:2]
    selected = {qid for qid, r in old.items() if r["intent_id"] in families}
    if (len(selected) != 12 or set(manifest.get("query_ids", [])) != selected
            or set(manifest.get("selected_intent_ids", [])) != set(families)):
        raise ValueError("Pilot must use all six inputs of the two fixed hash-selected DEV families")
    plans = keyed(manifest["queries"])
    if set(plans) != selected:
        raise ValueError("Pilot plans omit selected inputs, including zero-proposal inputs")
    prompt = json.loads(args.prompt.read_text())
    if (tuple(prompt["labels"]) != LABELS or set(prompt["criteria"]) != set(CRITERIA)
            or prompt["min_label_mass"] != .9):
        raise ValueError("Require fixed five labels, two criteria and answer-format mass guard0.90")
    expected, proposals = set(), {}
    for qid, plan in plans.items():
        original = old[qid]
        candidates = source[qid]["candidate_ids"][:30]
        if (candidates[:20] != original["candidate_ids"]
                or new[qid]["candidate_ids"][:10] != candidates[20:]):
            raise ValueError("Pilot's original30 candidates or cached scores changed")
        scores = [r[0] for r in original["scores"]] + new[qid]["scores"][:10]
        actual = controller.make_plan(qid, candidates, scores, controller.ACAConfig()).to_mapping()
        if any(plan.get(k) != v for k, v in actual.items()):
            raise ValueError("Manifest does not reproduce the frozen controller plan")
        for prop in plan["proposals"]:
            identity = qid, prop["challenger_id"], prop["incumbent_id"]
            if identity in proposals:
                raise ValueError("Duplicate fixed candidate pair")
            proposals[identity] = prop
            expected.update((*identity, criterion, order) for criterion in CRITERIA for order in ORDERS)
    judgments = rows(args.inputs)
    if (len(judgments) != len(expected) or len({key(r) for r in judgments}) != len(judgments)
            or {key(r) for r in judgments} != expected
            or manifest.get("expected_judgments") != len(expected)):
        raise ValueError("Pairwise plan must contain exactly four intended observations per proposal")
    for item in judgments:
        q = source[item["query_id"]]
        p = proposals[item["query_id"], item["challenger_id"], item["incumbent_id"]]
        if (item.get("pair_id") != p["pair_id"]
                or item["intent_id"] != q["intent_id"]
                or item["reference_group"] != q["reference_group"]
                or item["reference_signature"] != q["reference_signature"]
                or item["instruction"] != q["instruction"]
                or item["reference_image"] != q["reference_image"]
                or item["challenger_image"] != q["candidate_images"][item["challenger_id"]]
                or item["incumbent_image"] != q["candidate_images"][item["incumbent_id"]]):
            raise ValueError("Pairwise input altered original text, image roles, or fixed pair identity")
        for field in ("reference_image", "challenger_image", "incumbent_image"):
            if not Path(item[field]).is_absolute() or not Path(item[field]).is_file():
                raise ValueError("Pairwise comparisons require actual absolute staged image paths")
    image_records = frozen.image_manifest([
        {"reference": Path(r["reference_image"]), "candidates": {
            r["challenger_id"]: Path(r["challenger_image"]), r["incumbent_id"]: Path(r["incumbent_image"])}}
        for r in judgments]) if judgments else {}
    gallery = {str(Path(r["image_path"]).resolve()): r for r in rows(ROOT / "results/full_gallery/full_gallery_manifest.jsonl") if r.get("decoded")}
    for path, record in image_records.items():
        if path not in gallery or record["sha256"] != gallery[path]["sha256"]:
            raise ValueError("An actual input image differs from its pinned gallery identity")
    return protocol, manifest, prompt, judgments, image_records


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
        if (identity in result or identity not in intended
                or record.get("run_fingerprint") != fingerprint):
            raise ValueError("Duplicate, unplanned or foreign pairwise journal entry")
        if record["input_fingerprint"] != frozen.fingerprint(intended[identity]):
            raise ValueError("Journal entry input content changed")
        validate_result(record["result"], min_mass)
        a, b = candidate_order(intended[identity])
        if record["result"]["candidate_label_map"] != {"A": a[0], "B": b[0]}:
            raise ValueError("Actual A/B image identity mapping changed")
        result[identity] = record
    return result


def execute(args):
    _, manifest, prompt, judgments, image_records = validate_inputs(args)
    if args.validate_only:
        print(json.dumps({"validated": True, "selected_queries": 12,
                          "planned_comparisons": len(judgments), "image_slots": 3 * len(judgments),
                          "model_inference_performed": False}, indent=2))
        return 0
    if args.check_tokenizer_only:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True,
                                                  min_pixels=args.min_pixels, max_pixels=args.max_pixels, use_fast=False)
        ids = {}
        for r in judgments:
            text = processor.apply_chat_template(messages(r, prompt), tokenize=False, add_generation_prompt=True)
            actual = answer_token_ids(processor.tokenizer, text)
            if ids and actual != ids:
                raise ValueError("Label token IDs differ between actual answer boundaries")
            ids = actual
        print(json.dumps({"tokenizer_checked": True, "label_token_ids": ids,
                          "actual_prompt_boundaries_checked": len(judgments),
                          "model_inference_performed": False}, indent=2))
        return 0
    baseline = json.loads((ROOT / "results/development_full/shards/shard_0/model_scores.jsonl.provenance.json").read_text())["configuration"]
    config = {
        "model_id": args.model_id, "model_path": str(args.model_path.resolve()), "model_revision": args.revision,
        "dtype": "bfloat16", "attention_implementation": "sdpa", "seed": args.seed,
        "min_pixels": args.min_pixels, "max_pixels": args.max_pixels, "batch_size": args.batch_size,
        "model_files": {p.name: {"bytes": p.stat().st_size} for p in args.model_path.iterdir() if p.is_file()},
        "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "Pillow")},
        "protocol_sha256": args.protocol_sha256, "manifest_sha256": sha(args.manifest),
        "inputs_sha256": sha(args.inputs), "prompt_sha256": sha(args.prompt),
        "system_prompt": prompt["system_prompt"], "criteria": prompt["criteria"],
        "labels": prompt["labels"], "min_label_mass": prompt["min_label_mass"],
        "script_sha256": sha(Path(__file__)), "scorer_sha256": sha(Path(aca_verifier.__file__)),
        "frozen_loader_sha256": sha(Path(frozen.__file__)), "images": image_records,
        "images_per_comparison": 3, "new_pointwise_scoring_used": False,
        "confirmatory_performance_claim": False,
    }
    for field in ("model_id", "model_path", "model_revision", "dtype", "attention_implementation",
                  "min_pixels", "max_pixels", "seed", "model_files", "packages"):
        if config[field] != baseline[field]:
            raise ValueError(f"Frozen model initialization profile differs: {field}")
    if config["frozen_loader_sha256"] != baseline["script_sha256"]:
        raise ValueError("Unchanged checkpoint loader source is not the original validated collector")
    fp = frozen.fingerprint(config)
    output = args.output.resolve(); output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_suffix(output.suffix + ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def companion(suffix): return output.with_suffix(output.suffix + suffix)
    provenance_path = companion(".provenance.json")
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        if provenance["run_fingerprint"] != fp:
            raise ValueError("Existing pairwise outputs belong to another frozen configuration")
    else:
        if any(p.exists() for p in (output, companion(".judgments.jsonl"), companion(".batches.jsonl"))):
            raise ValueError("Existing output has no matching provenance")
        provenance = {"run_fingerprint": fp, "configuration": config,
                      "started_utc": datetime.now(timezone.utc).isoformat(),
                      "hostname": os.uname().nodename, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    intended = {key(r): r for r in judgments}
    journal = load_journal(companion(".judgments.jsonl"), fp, intended, prompt["min_label_mass"])
    pending = [r for r in judgments if key(r) not in journal]
    resumed = bool(journal)
    def cache():
        frozen.atomic_jsonl(output, [journal[key(r)] for r in judgments if key(r) in journal])
    if not pending:
        cache()
        if not companion(".summary.json").exists():
            companion(".summary.json").write_text(json.dumps({
                "event": "complete", "selected_queries": 12,
                "successful_comparisons": len(journal), "expected_comparisons": len(judgments),
                "actual_new_image_slots": 3 * len(journal), "run_fingerprint": fp,
                "model_inference_performed": False, "confirmatory_AP_claim": False,
                "logical_reused_pointwise_judgments": 12 * 30,
            }, indent=2) + "\n")
        print(json.dumps({"event": "already_complete", "comparisons": len(journal)}))
        return 0
    started = time.monotonic()
    args.rewrite_system = frozen.REWRITE_SYSTEM  # Loader compatibility only; never used.
    model = PairwiseQwen(args, prompt)
    provenance["runtime"] = model.runtime
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"event": "model_loaded", **model.runtime}), flush=True)
    for start in range(0, len(pending), args.batch_size):
        batch = pending[start:start + args.batch_size]
        try:
            results, stats = model.score_pairwise_batch(batch)
            if len(results) != len(batch):
                raise ValueError("Comparative result count differs from actual input count")
        except Exception as exc:
            frozen.append_jsonl(companion(".failures.jsonl"), {"run_fingerprint": fp,
                "batch_keys": [list(key(r)) for r in batch], "error_type": type(exc).__name__, "error": str(exc)})
            raise
        for item, result in zip(batch, results):
            record = {**item, "run_fingerprint": fp, "input_fingerprint": frozen.fingerprint(item), "result": result}
            frozen.append_jsonl(companion(".judgments.jsonl"), record)
            journal[key(item)] = record
        frozen.append_jsonl(companion(".batches.jsonl"), {"run_fingerprint": fp, "batch_offset": start, **stats})
        cache()
        progress = {"event": "comparative_batch_complete", "successful_comparisons": len(journal),
                    "expected_comparisons": len(judgments), "elapsed_seconds": time.monotonic() - started}
        companion(".summary.json").write_text(json.dumps(progress, indent=2) + "\n")
        print(json.dumps(progress), flush=True)
    if set(journal) != set(intended):
        raise ValueError("Comparative pilot ended with incomplete planned observation coverage")
    summary = {"event": "complete", "selected_queries": 12, "successful_comparisons": len(journal),
               "expected_comparisons": len(judgments), "actual_new_image_slots": 3 * len(journal),
               "new_comparisons_this_process": len(pending), "wall_seconds": time.monotonic() - started,
               "resumed_before_this_process": resumed,
               "wall_seconds_scope": "Final process wall including model loading; excludes prior-process wall when resumed",
               "label_counts": dict(Counter(r["result"]["label"] for r in journal.values())),
               "answer_format_guard_failures": sum(not r["result"]["format_guard_passed"] for r in journal.values()),
               "logical_reused_pointwise_judgments": 12 * 30, "confirmatory_AP_claim": False,
               "run_fingerprint": fp, "model_runtime": model.runtime}
    companion(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "manifest", "protocol", "output", "model-path"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--protocol-sha256", required=True)
    p.add_argument("--prompt", type=Path, default=ROOT / "prompts/aca_pairwise_v1.json")
    p.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--revision", default="cc594898137f460bfe9f0759e9844b3ce807cfb5")
    p.add_argument("--seed", type=int, default=586)
    p.add_argument("--min-pixels", type=int, default=200704)
    p.add_argument("--max-pixels", type=int, default=401408)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--check-tokenizer-only", action="store_true")
    args = p.parse_args()
    if args.batch_size < 1 or not 0 < args.min_pixels <= args.max_pixels:
        raise ValueError("Require positive batch size and pixel bounds")
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
