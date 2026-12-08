#!/usr/bin/env python3
"""Prepare DEVELOPMENT-only ranks21--50 for original-wording verification.

All artifacts are new. Existing top20 scores and frozen experiments are read
only. The old four-shard assignment is retained to keep reference groups whole.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def by_id(rows: list[dict]) -> dict[str, dict]:
    result = {}
    for row in rows:
        qid = row["query_id"]
        if qid in result:
            raise ValueError(f"Duplicate query: {qid}")
        result[qid] = row
    return result


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode()


def jsonl_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True,
                              allow_nan=False) + "\n" for row in rows).encode()


def write_new_files(files: dict[Path, bytes]) -> None:
    for path, content in files.items():
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Refusing incompatible overwrite: {path}")
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(content)


def prepare(expanded_path: Path, baseline_manifest: Path, baseline_scores: Path,
            baseline_plan: Path, output: Path) -> dict:
    paths = [p.resolve() for p in (expanded_path, baseline_manifest, baseline_scores, baseline_plan)]
    expanded_path, baseline_manifest, baseline_scores, baseline_plan = paths
    expanded = by_id(read_rows(expanded_path))
    original = by_id(read_rows(baseline_manifest))
    cached = by_id(read_rows(baseline_scores))
    old_plan = json.loads(baseline_plan.read_text())
    if len(expanded) != 216 or set(expanded) != set(original) or set(expanded) != set(cached):
        raise ValueError("Require exactly all216 development query IDs in expansion and baseline cache")
    if (old_plan.get("input_count") != 216 or old_plan.get("shard_count") != 4
            or old_plan.get("split") != "development" or old_plan.get("heldout_inputs_used") is not False):
        raise ValueError("Baseline plan does not establish the complete development panel")
    identities = ("query_id", "intent_id", "reference_group", "reference_signature", "instruction",
                  "reference_image", "positives", "negatives", "split", "restricted_gallery", "gallery_size")
    inputs = {}
    for qid, row in expanded.items():
        base = original[qid]
        if any(row.get(k) != base.get(k) for k in identities):
            raise ValueError(f"Expanded retrieval changed original identity/instruction/labels: {qid}")
        if row["split"] != "development" or row["restricted_gallery"] is not False:
            raise ValueError("Only full-gallery development records are allowed")
        candidates = row["candidate_ids"]
        if (len(candidates) != 100 or len(set(candidates)) != 100
                or candidates[:20] != base["candidate_ids"]
                or row["reference_signature"] in candidates):
            raise ValueError(f"Require unique top100, exact original top20, and reference exclusion: {qid}")
        if set(row["candidate_images"]) != set(candidates):
            raise ValueError("Candidate image paths must cover exactly expanded top100")
        cache = cached[qid]
        if (cache["candidate_ids"] != base["candidate_ids"]
                or cache["intent_id"] != base["intent_id"]
                or cache["reference_group"] != base["reference_group"]
                or cache["positives"] != base["positives"] or cache["negatives"] != base["negatives"]):
            raise ValueError("Original-only score reuse is not aligned to the baseline candidates/labels")
        if len(cache["scores"]) != 20 or any(
            len(scores) != 3 or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores)
            for scores in cache["scores"]
        ):
            raise ValueError("Baseline cache lacks20 complete finite three-view score vectors")
        new = candidates[20:50]
        item = {key: row[key] for key in identities}
        item.update(component_id=row.get("component_id", row["reference_group"]),
                    candidate_ids=new,
                    candidate_images={cid: row["candidate_images"][cid] for cid in new},
                    candidate_ranks=list(range(21, 51)),
                    parent_top20_candidate_ids=candidates[:20],
                    source_topk=100, score_view_count=1,
                    score_instruction_source="original incoming instruction only; no rewrite generation")
        if item["component_id"] != item["reference_group"]:
            raise ValueError("Component aliases disagree")
        for image in [item["reference_image"], *item["candidate_images"].values()]:
            if not isinstance(image, str) or not Path(image).is_absolute() or not Path(image).is_file():
                raise ValueError("All image paths must be existing absolute staged paths")
        inputs[qid] = item
    sources = [{"path": str(path), "sha256": sha256(path)} for path in paths]
    output = output.resolve()
    plan = {
        "study": "breadth_vs_repetition_development", "split": "development",
        "heldout_inputs_used": False, "input_count": 216, "intent_count": 36,
        "reference_components": 36, "shard_count": 4,
        "candidate_rank_start": 21, "candidate_rank_end": 50,
        "new_candidates_per_input": 30, "views_per_candidate": 1,
        "expected_new_judgments": 6480,
        "baseline_top20_scores_reused": True,
        "baseline_cache": str(baseline_scores),
        "source_artifacts": sources, "shards": [],
    }
    files = {}
    covered, owners = set(), {}
    for old_entry in sorted(old_plan["shards"], key=lambda r: r["shard_id"]):
        qids = old_entry["query_ids"]
        if len(qids) != 54 or len(set(qids)) != 54 or covered.intersection(qids):
            raise ValueError("Baseline shards do not partition inputs into four complete groups")
        rows = [inputs[qid] for qid in sorted(qids)]
        for row in rows:
            group = row["reference_group"]
            if group in owners and owners[group] != old_entry["shard_id"]:
                raise ValueError("Reference component split across shards")
            owners[group] = old_entry["shard_id"]
        families = {}
        for row in rows:
            families.setdefault(row["intent_id"], []).append(row)
        if len(families) != 9 or any(len(rows) != 6 for rows in families.values()):
            raise ValueError("Each shard must contain nine whole six-wording families")
        folder = output / f"shard_{old_entry['shard_id']}"
        content = jsonl_bytes(rows)
        entry = {"shard_id": old_entry["shard_id"], "input_count": 54,
                 "query_ids": sorted(qids), "expected_new_judgments": 1620,
                 "reference_groups": sorted({r["reference_group"] for r in rows}),
                 "inputs": str(folder / "inputs.jsonl"),
                 "inputs_sha256": hashlib.sha256(content).hexdigest(),
                 "model_scores": str(folder / "model_scores.jsonl"),
                 "baseline_score_provenance": str((ROOT / "results/development_full/shards" /
                     f"shard_{old_entry['shard_id']}" / "model_scores.jsonl.provenance.json").resolve())}
        entry["baseline_score_provenance_sha256"] = sha256(Path(entry["baseline_score_provenance"]))
        files[folder / "inputs.jsonl"] = content
        plan["shards"].append(entry)
        covered.update(qids)
    if covered != set(inputs) or len(owners) != 36:
        raise ValueError("Shards omit intended inputs or whole reference groups")
    files[output / "shards.json"] = json_bytes(plan)
    write_new_files(files)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", type=Path, default=ROOT / "results/breadth_development/coverage/top100_manifest.jsonl")
    parser.add_argument("--baseline-manifest", type=Path, default=ROOT / "results/development_full/lincir/retrieval_manifest.jsonl")
    parser.add_argument("--baseline-scores", type=Path, default=ROOT / "results/development_full/model_scores.jsonl")
    parser.add_argument("--baseline-plan", type=Path, default=ROOT / "results/development_full/shards/shards.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/breadth_development/shards")
    args = parser.parse_args()
    plan = prepare(args.expanded, args.baseline_manifest, args.baseline_scores, args.baseline_plan, args.output)
    print(json.dumps({"inputs": plan["input_count"], "new_judgments": plan["expected_new_judgments"],
                      "shards": [{k: s[k] for k in ("shard_id", "input_count", "expected_new_judgments")}
                                 for s in plan["shards"]]}, indent=2))


if __name__ == "__main__":
    main()
