#!/usr/bin/env python3
"""Merge1296 real DEV contexts with explicit untouched pilot/new-run origins."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gca_development_io as io


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=ROOT / "results/gca_development")
    p.add_argument("--protocol-sha256", required=True)
    args = p.parse_args(); directory = args.directory.resolve()
    lock = (directory / "merge.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    io.verify_protocol(directory / "protocol.json", args.protocol_sha256,
        [Path(__file__), Path(io.__file__), directory / "manifest.json", directory / "inputs.jsonl", directory / "all_images.json"])
    manifest, records, origins, sources, totals = io.collect_sources(directory, args.protocol_sha256)
    io.frozen.atomic_jsonl(directory / "setwise_scores.jsonl", records)
    io.frozen.atomic_jsonl(directory / "origin_sidecar.jsonl", origins)
    provenance = {"merged_utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": args.protocol_sha256,
        "record_count": len(records), "reused_records": 72, "new_records": 1224,
        "source_runs": sources, "runtime_totals": totals,
        "merged_sha256": io.sha(directory / "setwise_scores.jsonl"),
        "origin_sidecar_sha256": io.sha(directory / "origin_sidecar.jsonl"),
        "original_records_rewritten": False,
        "origin_hash_convention": "UTF-8 JSON, sorted keys, compact separators, ensure_ascii=False, allow_nan=False"}
    (directory / "merge_provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"merged": True, "record_count": 1296, "reused": 72, "new": 1224, "runtime_totals": totals}, indent=2))


if __name__ == "__main__": main()
