#!/usr/bin/env python3
"""Replay fixed-budget policies from a JSONL score cache; never runs a VLM."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from budgeted_cir import (POLICIES, CachedQuery, aggregate_intents, evaluate_ranking,
                         paired_group_bootstrap, rerank, summarize, validate_cache)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=586)
    parser.add_argument("--random-seeds", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--expected-wordings", type=int, default=6)
    parser.add_argument("--rechecks", type=int, default=10)
    parser.add_argument("--synthetic", action="store_true",
                        help="Mark cache explicitly as a synthetic engineering fixture")
    args = parser.parse_args()
    if args.random_seeds < 1:
        parser.error("--random-seeds must be positive")
    queries = []
    with args.cache.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    queries.append(CachedQuery.from_mapping(json.loads(line)))
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError(f"Cache line {line_number}: {exc}") from exc
    validate_cache(queries)
    output = {"evidence_type": "synthetic_engineering_fixture" if args.synthetic else "cached_model_scores",
              "cache_path": str(args.cache.resolve()), "query_count": len(queries),
              "cache_sha256": hashlib.sha256(args.cache.read_bytes()).hexdigest(),
              "seed": args.seed, "rechecks": args.rechecks,
              "policies": {}, "comparisons": {}}
    all_intents = {}
    for policy in POLICIES:
        seed_count = args.random_seeds if policy == "random" else 1
        per_seed = []
        for seed_offset in range(seed_count):
            metrics = {}
            calls = set()
            for query in queries:
                # Derive stable seed per query, independent of cache row order.
                query_seed = int(hashlib.sha256(query.query_id.encode()).hexdigest()[:16], 16)
                result = rerank(query, policy, query_seed + args.seed + seed_offset,
                                args.rechecks)
                metrics[query.query_id] = evaluate_ranking(query, result.ranking)
                calls.add(result.verifier_calls)
            intents = aggregate_intents(queries, metrics)
            missing_wordings = {key: row["wordings"] for key, row in intents.items()
                                if row["wordings"] != args.expected_wordings}
            if missing_wordings:
                raise ValueError(f"Incomplete wording families: {missing_wordings}")
            per_seed.append(intents)
        # Average random-policy metrics over seeds at the intent level before
        # paired bootstrap; min-wording is computed separately per seed first.
        merged = {}
        for intent in per_seed[0]:
            merged[intent] = dict(per_seed[0][intent])
            for metric in merged[intent]:
                if metric not in ("reference_group", "wordings"):
                    merged[intent][metric] = sum(rows[intent][metric] for rows in per_seed) / seed_count
        all_intents[policy] = merged
        output["policies"][policy] = {"summary": summarize(merged),
                                      "calls_per_input": sorted(calls),
                                      "random_seed_count": seed_count,
                                      "intent_metrics": merged}
    for control in ("random", "entropy", "boundary", "head_margin"):
        for metric in ("worst_wording_ap10", "mean_ap10"):
            key = f"disagreement_minus_{control}:{metric}"
            output["comparisons"][key] = paired_group_bootstrap(
                all_intents["disagreement"], all_intents[control], metric,
                args.bootstrap, args.seed)
    output["comparisons"]["rank_impact_minus_disagreement:worst_wording_ap10"] = paired_group_bootstrap(
        all_intents["rank_impact"], all_intents["disagreement"],
        "worst_wording_ap10", args.bootstrap, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "evidence_type": output["evidence_type"],
                      "inputs": len(queries), "intents": len(all_intents["original"]),
                      "calls": {p: d["calls_per_input"] for p, d in output["policies"].items()}}, indent=2))


if __name__ == "__main__":
    main()
