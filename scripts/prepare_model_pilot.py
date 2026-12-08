#!/usr/bin/env python3
"""Stage a small, DEVELOPMENT-only real-model diagnostic on a restricted gallery.

The gallery deliberately contains selected families' annotated candidates plus
seeded official-index background images. It is unsuitable for full-benchmark
performance claims. No annotation is changed and no shortlist is selected here;
the actual retriever must produce the top-20 pool from the staged gallery.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import random
import time

from PIL import Image
import requests

DEFAULT_FAMILIES = ["mf_21b4a2a6e5b03554", "mf_05e95543774fb7c1"]
DEFAULT_SCRATCH = Path("/leonardo_scratch/large/userexternal/aaksoy00/ee586/model_pilot")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def image_metadata(content):
    with Image.open(io.BytesIO(content)) as im:
        im.load()
        return {"width": im.width, "height": im.height,
                "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}


def stage_image(signature, image_dir, local_cache_dirs):
    url = (f"https://i.pinimg.com/736x/{signature[:2]}/{signature[2:4]}/"
           f"{signature[4:6]}/{signature}.jpg")
    path = image_dir / (signature + ".jpg")
    record = {"signature": signature, "sig": signature, "url": url,
              "image_path": str(path.resolve())}
    try:
        if path.exists():
            record.update(image_metadata(path.read_bytes()), decoded=True, transport="resumed_file")
            return record
        for cache_dir in local_cache_dirs:
            cached = cache_dir / path.name
            if cached.exists():
                content = cached.read_bytes()
                record.update(image_metadata(content))
                path.write_bytes(content)
                record.update(decoded=True, transport="reused_local_cache", cache_source=str(cached.resolve()))
                return record
    except Exception as exc:
        # An invalid local file is not trusted; attempt the authoritative URL.
        record["cache_validation_error"] = str(exc)
    for attempt in range(1, 4):
        try:
            response = requests.get(url, timeout=(8, 25))
            record.update(http_status=response.status_code, attempts=attempt)
            response.raise_for_status()
            content = response.content
            record.update(image_metadata(content))
            temporary = path.with_suffix(".partial")
            temporary.write_bytes(content)
            temporary.replace(path)
            record.update(decoded=True, transport="https_download")
            return record
        except Exception as exc:
            record.update(decoded=False, error=str(exc), attempts=attempt)
            if attempt < 3:
                time.sleep(.25 * attempt)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", default=DEFAULT_FAMILIES)
    parser.add_argument("--gallery-size", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=586)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", type=Path, default=Path("results/model_pilot"))
    parser.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        parser.error("Use between one and twelve download workers")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    images = args.scratch_root.resolve() / "images"
    images.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("results/data_audit/strict_manifest.jsonl")
    all_rows = [json.loads(line) for line in manifest_path.open()]
    eligible = [r for r in all_rows if r["eligible"] and r["split"] == "development"]
    groups = defaultdict(list)
    for row in eligible:
        groups[row["intent_id"]].append(row)
    selected = []
    for fid in args.families:
        rows = sorted(groups[fid], key=lambda x: x["normalized_query_id"])
        assert len(rows) == 6 and len({r["instruction"] for r in rows}) == 6
        assert all(r["split"] == "development" for r in rows)
        selected.extend(rows)

    gallery_path = Path("external/pinpoint-dataset/index_signatures.txt")
    official = set(gallery_path.read_text().splitlines())
    roles = defaultdict(set)
    for row in selected:
        roles[row["reference_signature"]].add("selected_query_reference")
        for signature in row["positive_candidates"]:
            roles[signature].add("annotated_positive_for_selected_family")
        for signature in row["negative_candidates"]:
            roles[signature].add("annotated_negative_for_selected_family")
    required = set(roles)
    assert required <= official
    if args.gallery_size < len(required):
        parser.error("Gallery size cannot be smaller than required diagnostic images")
    background = random.Random(args.seed).sample(sorted(official - required), args.gallery_size - len(required))
    for signature in background:
        roles[signature].add("seeded_official_index_background")
    gallery = sorted(roles)
    plan = {"purpose": "restricted-gallery development real-model diagnostic",
            "not_full_gallery_benchmark": True,
            "label_conditioned_gallery": True,
            "construction": "All annotated positives, explicit negatives and references for the selected development families, then seeded background signatures from the official index. Actual model retrieval selects the top-20 shortlist without labels.",
            "selected_family_ids": args.families, "selected_query_ids": [r["normalized_query_id"] for r in selected],
            "families": len(args.families), "incoming_instructions": len(selected),
            "required_annotation_or_reference_signatures": len(required),
            "background_signatures": len(background), "requested_gallery_size": len(gallery),
            "background_seed": args.seed, "download_workers": args.workers,
            "strict_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "official_gallery_sha256": hashlib.sha256(gallery_path.read_bytes()).hexdigest(),
            "gallery_signature_sequence_sha256": hashlib.sha256(("\n".join(gallery) + "\n").encode()).hexdigest(),
            "image_root": str(images), "internal_rewrites": "pending: generate from each incoming instruction alone on the frozen model; do not substitute other benchmark variants",
            "semantic_status": "AI-assisted feasibility selection only; no human semantic certification or relabeling"}
    write_json(out / "pilot_plan.json", plan)
    (out / "gallery_requested_signatures.txt").write_text("\n".join(gallery) + "\n")
    print(json.dumps(plan, indent=2), flush=True)

    cache_dirs = [Path("results/data_audit/sample_images"), Path("results/data_audit/semantic_images"),
                  Path("results/model_pilot/precheck_images")]
    records = {}
    started = time.monotonic()
    # Start required reference/annotation images first so failures become visible
    # early; final manifests retain the original sorted signature order.
    queue = sorted(required) + sorted(set(gallery) - required)
    checkpoint = out / "downloads.progress.jsonl"
    with checkpoint.open("w") as log, ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = {executor.submit(stage_image, sig, images, cache_dirs): sig for sig in queue}
        for n, future in enumerate(as_completed(jobs), 1):
            record = future.result()
            sig = record["signature"]
            record["roles"] = sorted(roles[sig])
            records[sig] = record
            log.write(json.dumps(record) + "\n")
            log.flush()
            if n % 100 == 0 or n == len(queue):
                print(f"Staged {n}/{len(queue)}; decoded {sum(r['decoded'] for r in records.values())}; elapsed {time.monotonic()-started:.1f}s", flush=True)

    with (out / "gallery_manifest.jsonl").open("w") as f:
        for sig in gallery:
            f.write(json.dumps(records[sig]) + "\n")
    available = {sig for sig, record in records.items() if record["decoded"]}
    (out / "gallery_signatures.txt").write_text("\n".join(sorted(available)) + "\n")
    with (out / "queries.jsonl").open("w") as f:
        for row in selected:
            sig = row["reference_signature"]
            qid = row["normalized_query_id"]
            record = {"query_id": qid, "normalized_query_id": qid, "source_query_id": row["query_id"],
                      "intent_id": row["intent_id"], "component_id": row["component_id"],
                      "reference_group": row["component_id"], "split": "development",
                      "reference_signature": sig, "reference_image_path": str(images / (sig + ".jpg")),
                      "reference_image": str(images / (sig + ".jpg")), "reference_decoded": sig in available,
                      "instruction": row["instruction"],
                      "positive_candidates": row["positive_candidates"], "negative_candidates": row["negative_candidates"],
                      "positives": row["positive_candidates"], "negatives": row["negative_candidates"],
                      "available_positive_candidates": sorted(set(row["positive_candidates"]) & available),
                      "missing_positive_candidates": sorted(set(row["positive_candidates"]) - available),
                      "rewrites": [],
                      "rewrite_provenance": {"source_query_id": qid,
                          "source_instruction_sha256": hashlib.sha256(row["instruction"].encode()).hexdigest(),
                          "generator_id": "pending_frozen_model_generation", "benchmark_paraphrases_used": False}}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {"requested_gallery": len(gallery), "decoded_gallery": len(available),
               "failed_gallery": len(gallery) - len(available),
               "decoded_required": len(required & available), "required_total": len(required),
               "missing_required_signatures": sorted(required - available),
               "query_references_decoded": all(r["reference_signature"] in available for r in selected),
               "download_elapsed_seconds": time.monotonic() - started,
               "downloaded_or_reused_bytes": sum(r.get("bytes", 0) for r in records.values() if r["decoded"]),
               "transport_counts": dict(Counter(r.get("transport", "failed") for r in records.values())),
               "image_root": str(images), "ready_for_retrieval": all(r["reference_signature"] in available for r in selected)}
    write_json(out / "staging_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
