#!/usr/bin/env python3
"""Resume staging the exact pinned PinPoint gallery without touching pilot data.

The progress journal records successful decodes, byte hashes and failures. A
sorted complete manifest is written only after every official signature has
been attempted. Missing images stay explicit; no labels or images are replaced.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import threading
import time

from PIL import Image
import requests

ROOT = Path(__file__).resolve().parents[1]
PINNED_COMMIT = "059d6e4ae191d3f0775cbe2e9cf77baa0e714126"
PINNED_INDEX_SHA = "eb8a387ca71f70c85d84bb4f764b461bcca2a3500a773f80fbc33f18f533d095"
SCRATCH = Path("/leonardo_scratch/large/userexternal/aaksoy00/ee586/full_gallery")
LOCAL = threading.local()


def dump(path, value):
    temporary = path.with_suffix(path.suffix + ".temporary")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def bytes_metadata(content):
    with Image.open(io.BytesIO(content)) as im:
        image_format = im.format
        im.load()
        return {"width": im.width, "height": im.height, "image_format": image_format,
                "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def get_session():
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.headers.update({"User-Agent": "EEE586-PinPoint-Reproducibility-Research/1.0"})
    return LOCAL.session


def stage_one(signature, image_dir, old_record, pilot_record, attempts):
    path = image_dir / (signature + ".jpg")
    url = (f"https://i.pinimg.com/736x/{signature[:2]}/{signature[2:4]}/"
           f"{signature[4:6]}/{signature}.jpg")
    row = {"signature": signature, "sig": signature, "url": url,
           "image_path": str(path), "decoded": False}
    try:
        if path.is_file():
            content = path.read_bytes()
            actual_sha = hashlib.sha256(content).hexdigest()
            if old_record and old_record.get("decoded") and actual_sha == old_record.get("sha256"):
                # Hash equality preserves the previously recorded successful
                # decode; do not spend CPU decoding the same bytes twice.
                row.update(old_record)
                row.update(transport="verified_resume", sha256=actual_sha)
                return row
            row.update(bytes_metadata(content), decoded=True, transport="recovered_local_file")
            return row
        if pilot_record and pilot_record.get("decoded"):
            source = Path(pilot_record["image_path"])
            content = source.read_bytes()
            actual_sha = hashlib.sha256(content).hexdigest()
            if actual_sha != pilot_record["sha256"]:
                raise ValueError("Pilot source byte hash differs from its immutable manifest")
            metadata = bytes_metadata(content)
            try:
                os.link(source, path)
                transport = "verified_pilot_hardlink"
            except OSError:
                temporary = path.with_suffix(".partial")
                shutil.copyfile(source, temporary)
                temporary.replace(path)
                transport = "verified_pilot_copy"
            row.update(metadata, decoded=True, transport=transport,
                       reused_source=str(source), http_status=pilot_record.get("http_status"))
            return row
    except Exception as exc:
        row["local_cache_error"] = str(exc)
    for attempt in range(1, attempts + 1):
        try:
            response = get_session().get(url, timeout=(10, 35))
            row.update(attempts=attempt, http_status=response.status_code)
            if response.status_code in {404, 410}:
                row.update(error="CDN image is unavailable", transport="https_failed")
                return row
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After", "")
                delay = min(30., float(retry_after)) if retry_after.isdigit() else min(30., 2. ** attempt)
                if attempt < attempts:
                    time.sleep(delay)
                    continue
            response.raise_for_status()
            content = response.content
            row.update(bytes_metadata(content))
            temporary = path.with_suffix(".partial")
            temporary.write_bytes(content)
            temporary.replace(path)
            row.update(decoded=True, transport="https_download")
            return row
        except Exception as exc:
            row.update(error_type=type(exc).__name__, error=str(exc), attempts=attempt)
            if attempt < attempts:
                time.sleep(min(20., 2. ** (attempt - 1)) + random.Random(signature + str(attempt)).random())
    row["transport"] = "https_failed"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--scratch-root", type=Path, default=SCRATCH)
    parser.add_argument("--output", type=Path, default=ROOT / "results/full_gallery")
    parser.add_argument("--retry-failed", action="store_true", help="Retry previously exhausted failures on a resumed run")
    args = parser.parse_args()
    if not 1 <= args.workers <= 24 or not 1 <= args.attempts <= 8:
        parser.error("Use 1–24 workers and 1–8 attempts")
    repo = ROOT / "external/pinpoint-dataset"
    index_path = repo / "index_signatures.txt"
    index_bytes = index_path.read_bytes()
    actual_index_hash = hashlib.sha256(index_bytes).hexdigest()
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if actual_index_hash != PINNED_INDEX_SHA or commit != PINNED_COMMIT:
        raise ValueError("The official gallery or repository revision differs from the pinned release")
    signatures = index_bytes.decode().splitlines()
    if len(signatures) != 109600 or len(set(signatures)) != 109600:
        raise ValueError("Expected 109,600 unique signatures in the pinned full gallery")
    if any(len(s) != 32 or any(c not in "0123456789abcdef" for c in s) for s in signatures):
        raise ValueError("Invalid official image signature")
    signatures.sort()
    images = args.scratch_root.resolve() / "images"
    images.mkdir(parents=True, exist_ok=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    provenance = {"purpose": "Full pinned official PinPoint gallery image staging only; no model inference or held-out scoring",
                  "repository_commit": commit, "index_sha256": actual_index_hash,
                  "signature_count": len(signatures), "image_root": str(images),
                  "cdn_resolution_route": "736x", "workers": args.workers,
                  "max_attempts": args.attempts, "pid": os.getpid(),
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "journal_semantics": "Append-only completed attempts; latest record per signature on resume; successes hash-verified before reuse",
                  "failed_image_policy": "Preserve explicit failed records; never substitute images or relabel candidates"}
    prior_provenance = out / "staging_provenance.json"
    if prior_provenance.exists():
        old = json.loads(prior_provenance.read_text())
        if old["index_sha256"] != actual_index_hash or old["image_root"] != str(images):
            raise ValueError("Existing output was staged from a different gallery or image root")
    dump(prior_provenance, provenance)
    journal = out / "download_progress.jsonl"
    records = {}
    if journal.exists():
        with journal.open() as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    raise ValueError(f"Incomplete progress journal line {line_number}; preserve then repair the final line before resume")
                records[row["signature"]] = row
        if not records.keys() <= set(signatures):
            raise ValueError("Journal contains signatures outside the official gallery")
    pilot_path = ROOT / "results/model_pilot/gallery_manifest.jsonl"
    pilot = {}
    if pilot_path.exists():
        pilot = {r["signature"]: r for r in (json.loads(l) for l in pilot_path.open()) if r.get("decoded")}
    # Previously exhausted failures are retained unless explicitly retried.
    prior_failures = {s: r for s, r in records.items() if not r.get("decoded")}
    queue = [s for s in signatures if args.retry_failed or s not in prior_failures]
    completed = len(signatures) - len(queue)
    attempts_current = 0
    started = time.monotonic()
    last_progress = started
    new_bytes = 0
    current_transport = Counter()

    def progress(status):
        elapsed = time.monotonic() - started
        staged = completed
        rate = attempts_current / elapsed if elapsed else 0.
        value = {"status": status, "pid": os.getpid(), "signature_count": len(signatures),
                 "completed_this_process_or_retained_failure": staged,
                 "decoded_record_count": sum(r.get("decoded", False) for r in records.values()),
                 "failed_record_count": sum(not r.get("decoded", False) for r in records.values()),
                 "remaining": len(signatures) - staged, "elapsed_seconds": elapsed,
                 "completed_operations_this_process": attempts_current,
                 "operations_per_second_this_process": rate,
                 "eta_seconds_at_current_rate": (len(signatures) - staged) / rate if rate > 0 else None,
                 "transport_counts_this_process": dict(current_transport),
                 "downloaded_bytes_this_process": new_bytes,
                 "image_root": str(images), "manifest_written": status == "complete"}
        dump(out / "staging_progress.json", value)
        print(json.dumps(value), flush=True)
        return value

    print(json.dumps(provenance, indent=2), flush=True)
    iterator = iter(queue)
    pending = {}
    with journal.open("a") as log, ThreadPoolExecutor(max_workers=args.workers) as executor:
        def submit_next():
            try:
                sig = next(iterator)
            except StopIteration:
                return False
            future = executor.submit(stage_one, sig, images, records.get(sig), pilot.get(sig), args.attempts)
            pending[future] = sig
            return True

        for _ in range(args.workers * 4):
            if not submit_next():
                break
        while pending:
            done, _ = wait(pending, timeout=5., return_when=FIRST_COMPLETED)
            for future in done:
                sig = pending.pop(future)
                row = future.result()
                records[sig] = row
                log.write(json.dumps(row) + "\n")
                completed += 1
                attempts_current += 1
                transport = row.get("transport", "unknown")
                current_transport[transport] += 1
                if transport == "https_download":
                    new_bytes += row["bytes"]
                submit_next()
            now = time.monotonic()
            if completed % 100 == 0 or now - last_progress >= 10:
                log.flush()
                progress("running")
                last_progress = now
        log.flush()
    if set(records) != set(signatures):
        raise AssertionError("Every official signature needs an explicit final record")
    final = out / "fullgallery_manifest.jsonl"
    temporary = final.with_suffix(".jsonl.temporary")
    with temporary.open("w") as f:
        for sig in signatures:
            f.write(json.dumps(records[sig]) + "\n")
    temporary.replace(final)
    failures = [records[s] for s in signatures if not records[s].get("decoded")]
    (out / "failed_images.jsonl").write_text("".join(json.dumps(r) + "\n" for r in failures))
    success = [s for s in signatures if records[s].get("decoded")]
    (out / "available_signatures.txt").write_text("\n".join(success) + "\n")
    summary = progress("complete")
    summary.update(manifest_sha256=hashlib.sha256(final.read_bytes()).hexdigest(),
                   all_signatures_attempted=True, available_images=len(success),
                   unavailable_images=len(failures),
                   total_decoded_image_bytes=sum(r.get("bytes", 0) for r in records.values() if r.get("decoded")))
    dump(out / "staging_summary.json", summary)
    dump(out / "staging_progress.json", summary)


if __name__ == "__main__":
    main()
