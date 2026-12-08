#!/usr/bin/env python3
"""Exact DEV-only label-oracle capacity for one fixed grouped admission route.

No model comparisons are read or synthesized, and no route variants are searched.
"""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ((1, tuple(range(21, 29))), (5, tuple(range(29, 37))), (10, tuple(range(37, 45))))


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def ap(ranking, positives):
    count, total = 0, 0.
    for rank, candidate in enumerate(ranking[:10], 1):
        if candidate in positives:
            count += 1
            total += count / rank
    return total / min(10, len(positives))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/promotion_planning/gca_grouped_capacity.json")
    args = parser.parse_args()
    manifest = ROOT / "results/breadth_development/coverage/top100_manifest.jsonl"
    scored_path = ROOT / "results/breadth_development/rankings.jsonl"
    sources = rows(manifest)
    scored = {row["query_id"]: row for row in rows(scored_path)}
    if len(sources) != 216 or set(scored) != {row["query_id"] for row in sources}:
        raise ValueError("Need all216 original development inputs")
    per_query = []
    for source in sources:
        if source["split"] != "development":
            raise ValueError("Only development inputs are allowed")
        row = scored[source["query_id"]]
        if row["candidate_ids"] != source["candidate_ids"][:50]:
            raise ValueError("Cached candidate identities changed")
        ids, scores = row["candidate_ids"], row["original_scores"]
        anchors = sorted(range(20), key=lambda i: (-scores[i], i))
        baseline = [ids[i] for i in anchors] + ids[20:44]
        positives = set(source["positives"])
        best, best_choice = ap(baseline, positives), (0, 0, 0)
        any_harm = False
        for choices in itertools.product(range(9), repeat=3):
            ranking = baseline.copy()
            for choice, (slot, candidates) in zip(choices, GROUPS):
                if choice:
                    tail = candidates[choice - 1]
                    ranking[slot - 1], ranking[tail - 1] = ranking[tail - 1], ranking[slot - 1]
            value = ap(ranking, positives)
            any_harm = any_harm or value < ap(baseline, positives) - 1e-15
            if value > best + 1e-15:
                best, best_choice = value, choices
            elif abs(value - best) <= 1e-15 and sum(bool(c) for c in choices) < sum(bool(c) for c in best_choice):
                best_choice = choices
        record = {
            "query_id": source["query_id"], "intent_id": source["intent_id"],
            "reference_group": source["reference_group"],
            "original20_ap10": ap(baseline, positives),
            "label_oracle_ap10": best,
            "oracle_challenger_retrieval_ranks": [None if not choice else candidates[choice - 1]
                                                  for choice, (_, candidates) in zip(best_choice, GROUPS)],
            "subsets_enumerated": 729, "any_harmful_choice": any_harm,
        }
        for k in [30, 48, 50]:
            ranking = [ids[i] for i in sorted(range(k), key=lambda i: (-scores[i], i))]
            record[f"original{k}_ap10"] = ap(ranking, positives)
        per_query.append(record)
    families = defaultdict(list)
    for row in per_query:
        families[row["intent_id"]].append(row)
    if len(families) != 36 or any(len(v) != 6 for v in families.values()):
        raise ValueError("Need36 complete development families")
    summaries = {}
    for method in ["original20", "original30", "original48", "original50", "label_oracle"]:
        key = method + "_ap10"
        summaries[method] = {
            "mean_ap10": sum(sum(r[key] for r in v) / 6 for v in families.values()) / 36,
            "worst_wording_ap10": sum(min(r[key] for r in v) for v in families.values()) / 36,
        }
    result = {
        "role": "POSTHOC DEVELOPMENT LABEL-ORACLE CAPACITY; NOT MODEL PERFORMANCE",
        "inputs": 216, "families": 36,
        "groups": [{"incumbent_slot": slot, "challenger_retrieval_ranks": list(candidates)}
                   for slot, candidates in GROUPS],
        "route_variant_search_performed": False,
        "uses_challenger_pointwise_scores_for_routing": False,
        "uses_heldout_or_supplemental_data": False,
        "uses_actual_comparative_outputs": False,
        "actual_comparative_evidence_fabricated": False,
        "max_ranking_prompts": 26, "max_image_presentations": 100,
        "distinct_candidate_images_seen": 44,
        "summaries": summaries,
        "oracle_mean_minus_baseline_pp": {m: 100 * (summaries["label_oracle"]["mean_ap10"] - v["mean_ap10"])
                                          for m, v in summaries.items() if m != "label_oracle"},
        "oracle_worst_minus_baseline_pp": {m: 100 * (summaries["label_oracle"]["worst_wording_ap10"] - v["worst_wording_ap10"])
                                           for m, v in summaries.items() if m != "label_oracle"},
        "inputs_with_any_helpful_choice": sum(r["label_oracle_ap10"] > r["original20_ap10"] + 1e-15 for r in per_query),
        "inputs_with_any_harmful_choice": sum(r["any_harmful_choice"] for r in per_query),
        "source_artifacts": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                             for p in [manifest, scored_path, Path(__file__).resolve()]],
        "per_query": per_query,
        "scope": "Unavailable known-positive labels choose one of9 actions per fixed group. This is a capacity upper bound under this cache/route, not achievable policy accuracy or a guarantee. The three slots/grouping were specified before calculating this diagnostic; no variant search or threshold tuning.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(result, indent=2) + "\n"
    if args.output.exists() and args.output.read_text() != content:
        raise ValueError("Refusing incompatible overwrite of capacity diagnostic")
    args.output.write_text(content)
    print(json.dumps({"summaries": summaries,
                      "oracle_mean_minus_baseline_pp": result["oracle_mean_minus_baseline_pp"],
                      "inputs_with_any_helpful_choice": result["inputs_with_any_helpful_choice"]}, indent=2))


if __name__ == "__main__":
    main()
