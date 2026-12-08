#!/usr/bin/env python3
"""Recheck the pinned checkpoint bytes once for the full GCA development run."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path,
                        default=Path("/leonardo_scratch/large/userexternal/aaksoy00/ee586/models/qwen2.5-vl-7b"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/gca_development/model_integrity.json")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Preserve the prior checkpoint-verification record; use another output for a new check")
    started = time.monotonic()
    reference = ROOT / "results/model_pilot/model_checksums.json"
    before = sha(reference)
    pinned = json.loads(reference.read_text())
    if (pinned["model"] != "Qwen/Qwen2.5-VL-7B-Instruct"
            or pinned["revision"] != "cc594898137f460bfe9f0759e9844b3ce807cfb5"):
        raise ValueError("Unexpected historical checkpoint reference")
    results = []
    for item in pinned["files"]:
        path = args.model_path / item["file"]
        first = path.stat()
        digest = sha(path)
        last = path.stat()
        if (first.st_size != item["bytes"] or last.st_size != first.st_size
                or last.st_mtime_ns != first.st_mtime_ns or digest != item["sha256"]):
            raise ValueError(f"Checkpoint file differs from the pinned bytes: {path}")
        results.append({"file": item["file"], "bytes": last.st_size,
                        "sha256": digest, "matches_historical_sha256": True})
    if before != sha(reference):
        raise ValueError("Historical checksum reference changed during verification")
    record = {
        "status": "PASS", "checked_utc": datetime.now(timezone.utc).isoformat(),
        "model": pinned["model"], "revision": pinned["revision"],
        "model_path": str(args.model_path.resolve()),
        "reference_path": str(reference.relative_to(ROOT)), "reference_sha256": before,
        "verification_source_sha256": sha(Path(__file__)),
        "file_count": len(results), "total_bytes": sum(r["bytes"] for r in results),
        "files": results, "wall_seconds": time.monotonic() - started,
        "scope": "Actual pre-inference SHA256 recheck of checkpoint, tokenizer, template and configuration files; no neural inference",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({key: value for key, value in record.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    main()
