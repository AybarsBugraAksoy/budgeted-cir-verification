#!/usr/bin/env python3
"""Apply held-out text decisions and close ALL reviews before any score process."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from curate_development_rewrites import curate as apply_text_decisions
from heldout_contracts import (ROOT, json_bytes, load_protocol, read_rows, sha256,
                              unique_by_id, validate_panel, verify_review)

DEFAULT_PROTOCOL = ROOT/"results/heldout_full/protocol.json"
DEFAULT_PLAN = ROOT/"results/heldout_full/shards/shards.json"
DEFAULT_ANALYSIS_PLAN = ROOT/"results/heldout_full/analysis_plan.json"


def _plan(protocol_path: Path, plan_path: Path):
    protocol, binding = load_protocol(protocol_path)
    plan = json.loads(plan_path.read_text())
    validate_panel(plan, protocol, binding)
    source = plan["source"]
    for path_key, hash_key in (("retrieval_manifest", "retrieval_manifest_sha256"),
                               ("expected_queries", "expected_queries_sha256"),
                               ("strict_manifest", "strict_manifest_sha256"),
                               ("retrieval_provenance", "retrieval_provenance_sha256")):
        if sha256(Path(source[path_key])) != source[hash_key]:
            raise ValueError("A frozen held-out source changed after sharding")
    if (source["expected_queries_sha256"] != protocol["expected_queries_sha256"]
            or source["strict_manifest_sha256"] != protocol["strict_manifest_sha256"]
            or source["release_index_sha256"] != protocol["release_index_sha256"]):
        raise ValueError("Shard source hashes differ from the frozen held-out protocol")
    return protocol, binding, plan


def _score_artifacts(entry: dict) -> list[Path]:
    score = Path(entry["model_scores"])
    return [score, score.with_suffix(score.suffix+".provenance.json"),
            score.with_suffix(score.suffix+".judgments.jsonl")]


def _analysis_plan(path: Path, binding: dict) -> dict:
    metadata = json.loads(path.read_text())
    if metadata.get("protocol") != binding or not isinstance(metadata.get("frozen_files"), dict) or not metadata["frozen_files"]:
        raise ValueError("Outcome-independent analysis plan is missing its protocol or frozen dependency hashes")
    for relative, expected_hash in metadata["frozen_files"].items():
        candidate = Path(relative)
        target = (ROOT/candidate).resolve()
        if candidate.is_absolute() or not target.is_relative_to(ROOT) or not target.is_file() or sha256(target) != expected_hash:
            raise ValueError("A frozen held-out analysis dependency changed: " + relative)
    return {"path": str(path.resolve()), "sha256": sha256(path)}


def verify_closed(protocol_path: Path = DEFAULT_PROTOCOL, plan_path: Path = DEFAULT_PLAN,
                  closure_path: Path | None = None) -> dict:
    """Read-only verification of the global, pre-scoring eight-shard review gate."""
    protocol, binding, plan = _plan(protocol_path, plan_path)
    path = closure_path or Path(plan["review_closure"])
    closure = json.loads(path.read_text())
    if (closure.get("protocol") != binding
            or closure.get("shard_plan") != {"path": str(plan_path.resolve()), "sha256": sha256(plan_path)}
            or closure.get("review_rubric") != protocol["review_rubric"]
            or closure.get("all_reviews_closed_before_scoring") is not True
            or closure.get("score_artifacts_present_when_closed") is not False
            or closure.get("input_count") != protocol["expected_inputs"]
            or closure.get("expected_judgments") != 60*protocol["expected_inputs"]
            or closure.get("shard_count") != protocol["shard_count"]):
        raise ValueError("Global held-out review closure is missing or conflicts with the frozen protocol")
    analysis = closure.get("analysis_plan", {})
    if _analysis_plan(Path(analysis.get("path", "")), binding) != analysis:
        raise ValueError("Outcome-independent analysis plan changed after review closure")
    actual = [verify_review(entry, binding) for entry in sorted(plan["shards"], key=lambda row: row["shard_id"])]
    if closure.get("shards") != actual:
        raise ValueError("A held-out review, decision, input, or raw-generation artifact changed after global closure")
    return closure


def close_reviews(protocol_path: Path = DEFAULT_PROTOCOL, plan_path: Path = DEFAULT_PLAN,
                  closure_path: Path | None = None,
                  analysis_plan_path: Path = DEFAULT_ANALYSIS_PLAN) -> dict:
    protocol, binding, plan = _plan(protocol_path, plan_path)
    path = closure_path or Path(plan["review_closure"])
    if path.exists():
        return verify_closed(protocol_path, plan_path, path)
    if any(p.exists() for entry in plan["shards"] for p in _score_artifacts(entry)):
        raise ValueError("Scoring artifacts already exist; cannot retrospectively close held-out reviews")
    analysis = _analysis_plan(analysis_plan_path, binding)
    reviewed = [verify_review(entry, binding) for entry in sorted(plan["shards"], key=lambda row: row["shard_id"])]
    if sum(entry["input_count"] for entry in reviewed) != protocol["expected_inputs"]:
        raise ValueError("All held-out text reviews must finish before any score job")
    closure = {"protocol": binding,
               "shard_plan": {"path": str(plan_path.resolve()), "sha256": sha256(plan_path)},
               "review_rubric": protocol["review_rubric"],
               "analysis_plan": analysis,
               "closed_utc": datetime.now(timezone.utc).isoformat(),
               "split": "heldout", "heldout_inputs_used": True, "development_inputs_used": False,
               "all_reviews_closed_before_scoring": True, "score_artifacts_present_when_closed": False,
               "input_count": protocol["expected_inputs"], "rewrite_strings": 2*protocol["expected_inputs"],
               "expected_judgments": 60*protocol["expected_inputs"], "shard_count": protocol["shard_count"],
               "scope": "Frozen source-only AI-assisted text review; no independent semantic certification or automatic-deployment claim",
               "shards": reviewed}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_bytes(json_bytes(closure))
    temporary.replace(path)
    return verify_closed(protocol_path, plan_path, path)


def curate(shard_dir: Path, decisions_path: Path, protocol_path: Path = DEFAULT_PROTOCOL,
           plan_path: Path = DEFAULT_PLAN) -> dict:
    protocol, binding, plan = _plan(protocol_path, plan_path)
    folder = shard_dir.resolve()
    entries = [entry for entry in plan["shards"] if Path(entry["inputs"]).parent.resolve() == folder]
    if len(entries) != 1:
        raise ValueError("Review folder is not an intended held-out shard")
    entry = entries[0]
    if sha256(Path(entry["inputs"])) != entry["inputs_sha256"]:
        raise ValueError("Original held-out shard inputs changed before review")
    inputs = unique_by_id(read_rows(Path(entry["inputs"])))
    if set(inputs) != set(entry["query_ids"]) or any(
            row.get("split") != "heldout" or row.get("evaluation_protocol") != binding for row in inputs.values()):
        raise ValueError("Review inputs do not match the frozen held-out protocol")
    closure_path = Path(plan["review_closure"])
    if closure_path.exists():
        verify_closed(protocol_path, plan_path, closure_path)
        ledger = json.loads(Path(entry["rewrite_review"]).read_text())
        if (Path(ledger["decisions_file"]).resolve() != decisions_path.resolve()
                or ledger["decisions_sha256"] != sha256(decisions_path)):
            raise ValueError("All held-out reviews are globally closed; refusing changed decisions")
        return ledger
    if any(p.exists() for item in plan["shards"] for p in _score_artifacts(item)):
        raise ValueError("A score process started before all held-out reviews were closed")
    ledger = apply_text_decisions(folder, decisions_path, expected_count=entry["input_count"])
    ledger.update(protocol=binding, split="heldout", heldout_inputs_used=True, development_inputs_used=False,
                  review_rubric=protocol["review_rubric"],
                  shard_plan={"path": str(plan_path.resolve()), "sha256": sha256(plan_path)},
                  closure_required_before_scoring=True,
                  scope="Controlled AI-reviewed held-out paraphrase-allocation evaluation under the frozen protocol; not fully automatic end-to-end CIR")
    path = Path(entry["rewrite_review"])
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_bytes(json_bytes(ledger))
    temporary.replace(path)
    verify_review(entry, binding)
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--closure", type=Path)
    parser.add_argument("--analysis-plan", type=Path, default=DEFAULT_ANALYSIS_PLAN)
    parser.add_argument("--shard-dir", type=Path)
    parser.add_argument("--decisions", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--close-reviews", action="store_true")
    modes.add_argument("--verify-closed", action="store_true")
    args = parser.parse_args()
    if args.close_reviews or args.verify_closed:
        result = (close_reviews(args.protocol, args.plan, args.closure, args.analysis_plan)
                  if args.close_reviews else verify_closed(args.protocol, args.plan, args.closure))
        print(json.dumps({"status": "closed_and_verified", "input_count": result["input_count"],
                          "shard_count": result["shard_count"], "expected_judgments": result["expected_judgments"],
                          "protocol": result["protocol"]}, indent=2))
    else:
        if args.shard_dir is None or args.decisions is None:
            parser.error("Curation requires --shard-dir and --decisions, or use --close-reviews/--verify-closed")
        result = curate(args.shard_dir, args.decisions, args.protocol, args.plan)
        print(json.dumps({key: result[key] for key in ("inputs_reviewed", "rewrites_reviewed", "rewrites_edited", "source_sha256")}, indent=2))


if __name__ == "__main__":
    main()
