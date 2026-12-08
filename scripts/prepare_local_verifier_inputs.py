#!/usr/bin/env python3
"""Copy a top-20 verifier shard with paths to a locally staged gallery."""

import argparse
import json
from pathlib import Path
import re
import tempfile

from run_local_verifier import read_inputs


def image_path(images, signature):
    if not isinstance(signature, str) or re.fullmatch(r"[a-f0-9]{32}", signature) is None:
        raise ValueError(f"Invalid PinPoint image signature: {signature!r}")
    path = images / f"{signature}.jpg"
    if not path.is_file():
        raise FileNotFoundError(f"Stage this image before scoring: {path}")
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reviewed", type=Path, help="reviewed shard for scoring")
    source.add_argument("--original", type=Path, help="original shard for rewrite generation")
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="first N rows for a GPU smoke run")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    images = args.images.resolve()
    rows = []
    with (args.reviewed or args.original).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            reference = image_path(images, row["reference_signature"])
            row["reference_image"] = reference
            if "reference_image_path" in row:
                row["reference_image_path"] = reference
            row["candidate_images"] = {
                signature: image_path(images, signature) for signature in row["candidate_ids"]
            }
            rows.append(row)
            if len(rows) == args.limit:
                break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory) / args.output.name
        with staged.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        read_inputs(staged, require_rewrites=args.reviewed is not None)
        args.output.hardlink_to(staged)
    print(f"Prepared {len(rows)} verifier input(s) at {args.output}")


if __name__ == "__main__":
    main()
