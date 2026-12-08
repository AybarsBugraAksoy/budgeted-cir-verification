"""New full-DEV input, journal and multi-origin contracts; frozen GCA unchanged.

Collector fingerprints use UTF-8 JSON (ensure_ascii=False), matching the frozen
loader. Controller context IDs retain the controller's own serialization.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gca_verifier as scorer
from gca_verifier import CANDIDATE_LABELS, LABELS, candidate_order, frozen, validate_result
import grouped_setwise_admission as controller

PILOT = ROOT / "results/gca_smoke"
PUBLIC = ROOT / "results/breadth_development/coverage/top100_manifest.jsonl"
ORIGINAL = ROOT / "results/development_full/model_scores.jsonl"
GALLERY = ROOT / "results/full_gallery/fullgallery_manifest.jsonl"
PROMPT = ROOT / "prompts/gca_setwise_v1.json"
SHARD_SEED = "gca-development-shard-v1"
KEY_FIELDS = ("query_id", "group_id", "order")
PROFILE_FIELDS = ("model_id", "model_path", "model_revision", "dtype", "attention_implementation",
                  "seed", "min_pixels", "max_pixels", "batch_size", "max_input_tokens", "model_files",
                  "packages", "system_prompt", "labels", "min_label_mass", "scorer_sha256",
                  "frozen_loader_sha256", "format_guard_requires_allowed_global_greedy", "images_per_context")


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def key(row): return tuple(row[k] for k in KEY_FIELDS)
def record_sha(row): return frozen.fingerprint(row)
def artifact(path): return {"path": str(Path(path).resolve()), "sha256": sha(path)}
def companion(path, suffix): return Path(str(path) + suffix)


def unique(items, fields=("query_id",)):
    result = {}
    for row in items:
        k = tuple(row[f] for f in fields)
        if k in result: raise ValueError(f"Duplicate source key: {k}")
        result[k] = row
    return result


def verify_artifacts(items):
    seen = set()
    for item in items:
        p = Path(item["path"])
        p = p.resolve() if p.is_absolute() else (ROOT / p).resolve()
        if p in seen or sha(p) != item["sha256"]:
            raise ValueError(f"Duplicate or changed pinned artifact: {p}")
        seen.add(p)
    return seen


def verify_protocol(path, expected, required=()):
    if sha(path) != expected: raise ValueError("Frozen development protocol hash mismatch")
    protocol = read(path)
    bound = verify_artifacts(protocol["source_artifacts"])
    if not {Path(p).resolve() for p in required} <= bound:
        raise ValueError("Protocol omits a required source or input artifact")
    return protocol


def canonical_dataset():
    public = unique(rows(PUBLIC)); original = unique(rows(ORIGINAL))
    if len(public) != 216 or set(public) != set(original):
        raise ValueError("Require exact216 development queries and aligned actual original20 scores")
    counts = Counter(q["intent_id"] for q in public.values())
    components = {q["component_id"] for q in public.values()}
    if (len(counts) != 36 or set(counts.values()) != {6} or len(components) != 36
            or len({(q["intent_id"], q["component_id"]) for q in public.values()}) != 36
            or len({(q["intent_id"], q["reference_group"]) for q in public.values()}) != 36):
        raise ValueError("Require36 complete six-wording development components")
    plans, contexts = [], []
    for identity in sorted(public):
        q, old = public[identity], original[identity]
        if q["split"] != "development" or q["candidate_ids"][:20] != old["candidate_ids"]:
            raise ValueError("Non-development data or altered original20 candidate identities")
        plan = controller.make_plan(q["query_id"], q["candidate_ids"][:44],
                                    [x[0] for x in old["scores"]], controller.GCAConfig())
        metadata = {k: q[k] for k in ("intent_id", "reference_group", "reference_signature", "reference_image", "instruction")}
        plans.append({**plan.to_mapping(), **metadata, "component_id": q["component_id"],
                      "positives": q["positives"], "negatives": q["negatives"]})
        for group in plan.groups:
            for order in plan.config.orders:
                item = controller.expected_context(plan, group.group_id, order)
                contexts.append({**item, **metadata,
                                 "candidate_images": {cid: q["candidate_images"][cid] for cid in item["candidate_order"]}})
    return plans, contexts


def shard_queries(query_ids, reused):
    remaining = sorted(set(query_ids) - set(reused),
                       key=lambda qid: (hashlib.sha256((SHARD_SEED + ":" + qid).encode()).hexdigest(), qid))
    if len(remaining) != 204: raise ValueError("Exactly204 new queries required after pilot reuse")
    return [sorted(remaining[i::4]) for i in range(4)]


def wanted_paths(contexts):
    return {str(p.resolve()) for r in contexts for p in
            [Path(r["reference_image"]), *(p for _, p in candidate_order(r))]}


def hash_images(contexts, check_gallery=False):
    result = frozen.image_manifest([{"reference": Path(r["reference_image"]),
        "candidates": {cid: Path(path) for cid, path in r["candidate_images"].items()}} for r in contexts])
    if check_gallery:
        gallery = {str(Path(r["image_path"]).resolve()): r for r in rows(GALLERY) if r.get("decoded")}
        if any(p not in gallery or v["sha256"] != gallery[p]["sha256"] for p, v in result.items()):
            raise ValueError("Actual image bytes differ from original pinned full gallery")
    return result


def validate_central(directory):
    directory = Path(directory)
    manifest = read(directory / "manifest.json")
    ancestry = verify_artifacts(manifest["source_artifacts"])
    required = [PUBLIC, ORIGINAL, GALLERY, PROMPT, Path(scorer.__file__), Path(controller.__file__),
                Path(frozen.__file__), PILOT / "setwise_scores.jsonl", PILOT / "inputs.jsonl",
                PILOT / "manifest.json", PILOT / "protocol.json", PILOT / "setwise_scores.jsonl.provenance.json",
                directory / "model_integrity.json", ROOT / "results/model_pilot/model_checksums.json",
                ROOT / "scripts/verify_gca_model_integrity.py"]
    if not {p.resolve() for p in required} <= ancestry:
        raise ValueError("Prepared ancestry omits a required pilot/model/source identity")
    plans, expected = canonical_dataset()
    reused = sorted(read(PILOT / "manifest.json")["query_ids"])
    assignments = shard_queries([p["query_id"] for p in plans], reused)
    if (manifest.get("split") != "development" or manifest.get("query_count") != 216
            or manifest.get("family_count") != 36 or manifest.get("expected_judgments") != 1296
            or manifest.get("new_contexts") != 1224 or manifest.get("reused_contexts") != 72
            or manifest.get("query_ids") != [p["query_id"] for p in plans]
            or manifest.get("new_query_ids") != sorted({p["query_id"] for p in plans} - set(reused))
            or manifest.get("queries") != plans or manifest.get("reused_pilot_query_ids") != reused
            or manifest.get("shard_seed") != SHARD_SEED
            or [s["query_ids"] for s in manifest.get("shards", [])] != assignments):
        raise ValueError("Central manifest differs from exact fixed-setting complete DEV design")
    actual = rows(directory / "inputs.jsonl")
    if actual != expected: raise ValueError("Central1296 contexts differ from canonical actual inputs")
    pilot_inputs = rows(PILOT / "inputs.jsonl")
    if pilot_inputs != [r for r in expected if r["query_id"] in reused]:
        raise ValueError("Reused pilot inputs are not exactly the original72 contexts")
    images = read(directory / "all_images.json")
    if set(images) != wanted_paths(expected): raise ValueError("Central actual-image pin coverage changed")
    return manifest, expected, images


def validate_inputs(args):
    descriptor = read(args.manifest)
    directory = Path(descriptor["central_directory"])
    required = [Path(__file__), ROOT / "scripts/run_gca_development.py", Path(scorer.__file__),
                Path(controller.__file__), Path(frozen.__file__), args.manifest, args.inputs, args.prompt,
                directory / "manifest.json", directory / "inputs.jsonl", directory / "all_images.json",
                PUBLIC, ORIGINAL, GALLERY, directory / "model_integrity.json",
                ROOT / "results/model_pilot/model_checksums.json", ROOT / "scripts/verify_gca_model_integrity.py"]
    protocol = verify_protocol(args.protocol, args.protocol_sha256, required)
    manifest, all_contexts, pins = validate_central(directory)
    shard = descriptor.get("shard_id")
    if isinstance(shard, bool) or not isinstance(shard, int) or not 0 <= shard < 4:
        raise ValueError("Require planned development shard0–3")
    planned = manifest["shards"][shard]
    contexts = [r for r in all_contexts if r["query_id"] in planned["query_ids"]]
    if (descriptor.get("role") != "gca-development-shard" or descriptor.get("query_ids") != planned["query_ids"]
            or descriptor.get("query_count") != 51 or descriptor.get("expected_judgments") != 306
            or Path(planned["manifest_path"]).resolve() != args.manifest.resolve()
            or Path(planned["inputs_path"]).resolve() != args.inputs.resolve()
            or rows(args.inputs) != contexts or len(contexts) != 306):
        raise ValueError("Shard must contain its exact51 planned queries/306 contexts")
    verify_artifacts(descriptor["source_artifacts"])
    prompt = read(args.prompt)
    if prompt != read(PROMPT): raise ValueError("Frozen original GCA prompt changed")
    images = hash_images(contexts)
    if images != {p: pins[p] for p in wanted_paths(contexts)}:
        raise ValueError("New actual source images differ from frozen preparation pins")
    return protocol, descriptor, prompt, contexts, images


def check_record(record, expected, run):
    if (record.get("run_fingerprint") != run or record.get("input_fingerprint") != frozen.fingerprint(expected)
            or any(record.get(k) != v for k, v in expected.items())):
        raise ValueError("Actual journal input identity/provenance changed")
    result = record["result"]
    validate_result(result, .9)
    if result["candidate_label_map"] != expected["candidate_label_map"]:
        raise ValueError("Actual nine candidate-label identities changed")
    grids, merge = result["image_grid_thw"], result["spatial_merge_size"]
    if (isinstance(merge, bool) or not isinstance(merge, int) or merge < 1
            or any(len(g) != 3 or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in g) for g in grids)
            or [math.prod(g) // (merge * merge) for g in grids] != result["visual_tokens_per_image"]
            or sum(result["visual_tokens_per_image"]) != result["visual_tokens"]
            or not 1 <= result["input_tokens"] <= 8192):
        raise ValueError("Actual ten-image token/grid contract changed")


def load_journal(path, run, contexts, embedded_batches=True):
    path = Path(path)
    if not path.exists(): return {}
    data = path.read_text()
    if data and not data.endswith("\n"): raise ValueError("Incomplete append-only journal tail")
    intended = {key(r): r for r in contexts}; result = {}
    for row in [json.loads(x) for x in data.splitlines() if x.strip()]:
        k = key(row)
        if k in result or k not in intended: raise ValueError("Duplicate or unplanned journal key")
        if k != key(contexts[len(result)]):
            raise ValueError("Append-only journal is not the exact planned input prefix")
        check_record(row, intended[k], run)
        if embedded_batches:
            batch = row.get("batch_stats", {})
            if (batch.get("context_key") != list(k) or batch.get("run_fingerprint") != run
                    or batch.get("batch_offset") != len(result) or batch.get("batch_size") != 1
                    or batch.get("image_slots") != 10):
                raise ValueError("New journal row lacks its actual atomic batch statistics")
            for f in ("input_tokens", "visual_tokens", "image_grid_thw", "spatial_merge_size"):
                if batch.get(f) != row["result"][f]: raise ValueError("Embedded actual batch stats disagree with result")
        result[k] = row
    if list(result) != [key(r) for r in contexts[:len(result)]]:
        raise ValueError("Append-only journal is not the exact planned input prefix")
    return result


def audit_run(cache_path, contexts, expected_protocol, profile, image_pins, is_pilot=False):
    cache_path = Path(cache_path)
    provenance = read(companion(cache_path, ".provenance.json"))
    config, run = provenance["configuration"], provenance["run_fingerprint"]
    if frozen.fingerprint(config) != run or config["protocol_sha256"] != expected_protocol:
        raise ValueError("Actual source run fingerprint/protocol differs")
    folder = cache_path.parent
    script = ROOT / "scripts" / ("run_gca_setwise_pilot.py" if is_pilot else "run_gca_development.py")
    bindings = {"script_sha256": sha(script), "scorer_sha256": sha(Path(scorer.__file__)),
                "frozen_loader_sha256": sha(Path(frozen.__file__)), "prompt_sha256": sha(PROMPT),
                "manifest_sha256": sha(folder / "manifest.json"), "inputs_sha256": sha(folder / "inputs.jsonl")}
    if not is_pilot:
        descriptor = read(folder / "manifest.json")
        bindings["shared_io_sha256"] = sha(Path(__file__))
        bindings["central_manifest_sha256"] = sha(Path(descriptor["central_directory"]) / "manifest.json")
        bindings.update({"shard_id": descriptor["shard_id"], "query_count": 51, "expected_contexts": 306})
    if any(config.get(k) != value for k, value in bindings.items()):
        raise ValueError("Actual source configuration omits or changes a required source/input fingerprint")
    if any(config.get(k) != profile[k] for k in PROFILE_FIELDS):
        raise ValueError("Model/scorer/prompt/profile differs across source runs")
    if config["images"] != {p: image_pins[p] for p in wanted_paths(contexts)}:
        raise ValueError("Actual source run image identities changed")
    journal = load_journal(companion(cache_path, ".judgments.jsonl"), run, contexts, not is_pilot)
    cached = rows(cache_path)
    if len(cached) != len(contexts) or cached != [journal.get(key(r)) for r in contexts]:
        raise ValueError("Source cache/journal incomplete, duplicated or changed")
    vocab = read(Path(config["model_path"]) / "tokenizer.json")["model"]["vocab"]
    ids = {k: vocab[k] for k in LABELS}
    if any(r["result"]["label_token_ids"] != ids for r in cached):
        raise ValueError("Actual answer IDs differ from frozen checkpoint tokenizer")
    batches = rows(companion(cache_path, ".batches.jsonl"))
    if len(batches) != len(contexts): raise ValueError("Source batch ledger is incomplete")
    if not is_pilot and batches != [r["batch_stats"] for r in cached]:
        raise ValueError("Derived batch cache differs from atomic actual journal")
    for index, (r, b) in enumerate(zip(cached, batches)):
        if b["run_fingerprint"] != run or b["batch_offset"] != index or b["batch_size"] != 1 or b["image_slots"] != 10:
            raise ValueError("Source runtime batch identity/count mismatch")
        for f in ("input_tokens", "visual_tokens", "image_grid_thw", "spatial_merge_size"):
            if b[f] != r["result"][f]: raise ValueError("Actual batch grids/token totals changed")
    failures = companion(cache_path, ".failures.jsonl")
    if failures.exists() and failures.read_text().strip():
        raise ValueError("Recorded failed attempts require explicit additional cost review before merge")
    summary = read(companion(cache_path, ".summary.json"))
    if (summary.get("event") != "complete" or summary.get("run_fingerprint") != run
            or summary.get("successful_contexts") != len(contexts)
            or summary.get("expected_contexts") != len(contexts)
            or summary.get("actual_new_image_slots") != len(contexts) * 10):
        raise ValueError("Source summary does not prove complete actual collection")
    names = [cache_path, *(companion(cache_path, s) for s in (".judgments.jsonl", ".batches.jsonl", ".provenance.json", ".summary.json"))]
    processes_path = companion(cache_path, ".processes.jsonl")
    processes = rows(processes_path) if processes_path.exists() else []
    if processes_path.exists(): names.append(processes_path)
    if not is_pilot:
        starts = [p["process_id"] for p in processes if p.get("event") == "start"]
        ends = [p["process_id"] for p in processes if p.get("event") in ("complete", "failed")]
        if len(set(starts)) != len(starts) or len(set(ends)) != len(ends) or set(starts) != set(ends):
            raise ValueError("Interrupted processes require explicit missing-cost review before merge")
    wall = sum(x["wall_seconds"] for x in processes if x.get("event") in ("complete", "failed")) if processes else summary["wall_seconds"]
    source = {"origin": "pilot" if is_pilot else "new", "cache_path": str(cache_path.resolve()),
              "run_fingerprint": run, "configuration": config, "runtime": provenance.get("runtime"),
              "summary": summary, "processes": processes, "artifacts": [artifact(p) for p in names],
              "runtime_totals": {"contexts": len(cached), "image_presentations": len(cached) * 10,
                  "input_tokens": sum(b["input_tokens"] for b in batches), "visual_tokens": sum(b["visual_tokens"] for b in batches),
                  "gpu_forward_seconds": sum(b["gpu_forward_seconds"] for b in batches),
                  "preprocessing_seconds": sum(b["preprocessing_seconds"] for b in batches),
                  "peak_memory_allocated_bytes": max(b["peak_memory_allocated_bytes"] for b in batches),
                  "peak_memory_reserved_bytes": max(b["peak_memory_reserved_bytes"] for b in batches),
                  "process_wall_seconds": wall, "resumed": bool(summary.get("resumed_before_this_process")),
                  "recorded_failures": 0}}
    return cached, source


def merge_records(source_records, contexts):
    combined, origins = {}, {}
    for records, source in source_records:
        cache_path = source["cache_path"]; cache_sha = sha(cache_path)
        for record in records:
            k = key(record)
            if k in combined: raise ValueError("Duplicate origin for an actual development context")
            combined[k] = record
            origins[k] = {**{f: record[f] for f in KEY_FIELDS}, "origin": source["origin"],
                          "source_cache": cache_path, "source_cache_sha256": cache_sha,
                          "source_key": list(k), "source_run_fingerprint": source["run_fingerprint"],
                          "record_sha256": record_sha(record), "record_hash_serialization": "UTF-8 JSON, sorted keys, compact separators, ensure_ascii=False, allow_nan=False"}
    if set(combined) != {key(r) for r in contexts} or len(combined) != 1296:
        raise ValueError("Full merge requires exactly all1296 real context keys")
    return [combined[key(r)] for r in contexts], [origins[key(r)] for r in contexts]


def aggregate_runtime(sources):
    result = {}
    for name, chosen in (("reused", [s for s in sources if s["origin"] == "pilot"]),
                         ("new", [s for s in sources if s["origin"] == "new"]), ("total", sources)):
        values = [s["runtime_totals"] for s in chosen]
        result[name] = {k: sum(v[k] for v in values) for k in
                        ("contexts", "image_presentations", "input_tokens", "visual_tokens", "gpu_forward_seconds", "preprocessing_seconds", "process_wall_seconds", "recorded_failures")}
        result[name].update({k: max(v[k] for v in values) for k in ("peak_memory_allocated_bytes", "peak_memory_reserved_bytes")})
        result[name]["resumed_sources"] = sum(v["resumed"] for v in values)
    return result


def collect_sources(directory, protocol_sha):
    directory = Path(directory)
    manifest, contexts, pins = validate_central(directory)
    if hash_images(contexts) != pins:
        raise ValueError("Actual full-development image bytes changed before merge/audit")
    profile = read(PILOT / "setwise_scores.jsonl.provenance.json")["configuration"]
    pilot_contexts = [r for r in contexts if r["query_id"] in manifest["reused_pilot_query_ids"]]
    oldsha = read(PILOT / "setwise_scores.jsonl.provenance.json")["configuration"]["protocol_sha256"]
    sources = [audit_run(PILOT / "setwise_scores.jsonl", pilot_contexts, oldsha, profile, pins, True)]
    for shard in manifest["shards"]:
        selected = [r for r in contexts if r["query_id"] in shard["query_ids"]]
        sources.append(audit_run(shard["cache_path"], selected, protocol_sha, profile, pins))
    records, origins = merge_records(sources, contexts)
    return manifest, records, origins, [s for _, s in sources], aggregate_runtime([s for _, s in sources])


def validate_merged(directory):
    directory = Path(directory)
    protocol = directory / "protocol.json"
    digest = protocol.with_suffix(".sha256").read_text().split()[0]
    verify_protocol(protocol, digest, [Path(__file__), ROOT / "scripts/merge_gca_development.py",
                                    directory / "manifest.json", directory / "inputs.jsonl", directory / "all_images.json"])
    result = collect_sources(directory, digest)
    manifest, records, origins, sources, totals = result
    if rows(directory / "setwise_scores.jsonl") != records or rows(directory / "origin_sidecar.jsonl") != origins:
        raise ValueError("Merged records/origin sidecar differ from unchanged actual source caches")
    provenance = read(directory / "merge_provenance.json")
    if (provenance.get("protocol_sha256") != digest or provenance.get("source_runs") != sources
            or provenance.get("runtime_totals") != totals or provenance.get("record_count") != 1296
            or provenance.get("merged_sha256") != sha(directory / "setwise_scores.jsonl")
            or provenance.get("origin_sidecar_sha256") != sha(directory / "origin_sidecar.jsonl")):
        raise ValueError("Merge provenance changed or hides source runs/costs")
    return result
