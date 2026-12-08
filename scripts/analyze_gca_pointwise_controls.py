#!/usr/bin/env python3
"""DEV-only cached controls and an independent monotonicity check of GCA capacity.

No comparative model outputs are synthesized.  The independent oracle check
uses AP's monotonicity in binary positive indicators rather than enumerating
729 combinations like the original capacity implementation.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ((1, range(20, 28)), (5, range(28, 36)), (10, range(36, 44)))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def ap(ranking, positives):
    relevant = [int(item in positives) for item in ranking[:10]]
    return sum(sum(relevant[:i + 1]) / (i + 1) for i, yes in enumerate(relevant) if yes) / min(10, len(positives))


def main():
    manifest_path = ROOT / "results/breadth_development/coverage/top100_manifest.jsonl"
    scores_path = ROOT / "results/breadth_development/rankings.jsonl"
    capacity_path = ROOT / "results/promotion_planning/gca_grouped_capacity.json"
    manifest = rows(manifest_path)
    scored = {r["query_id"]: r for r in rows(scores_path)}
    capacity = json.loads(capacity_path.read_text())
    oracle = {r["query_id"]: r for r in capacity["per_query"]}
    if len(manifest) != 216 or set(scored) != set(oracle) or set(scored) != {r["query_id"] for r in manifest}:
        raise ValueError("Require complete matching DEV panel")
    results = []
    for source in manifest:
        if source["split"] != "development":
            raise ValueError("Only development data allowed")
        item = scored[source["query_id"]]
        ids, scores = item["candidate_ids"], item["original_scores"]
        if ids != source["candidate_ids"][:50] or len(set(ids)) != 50:
            raise ValueError("Cached identity mismatch")
        positives = set(source["positives"])
        anchors = sorted(range(20), key=lambda i: (-scores[i], i))
        base = [ids[i] for i in anchors] + ids[20:44]
        pointwise = base.copy()
        ideal = base.copy()
        for slot, tail_indices in GROUPS:
            incumbent = base[slot - 1]
            candidate_indices = [ids.index(incumbent)] + list(tail_indices)
            # Keep incumbent on exact score ties, then earlier retrieval rank.
            winner = max(candidate_indices, key=lambda i: (scores[i], i == ids.index(incumbent), -i))
            if ids[winner] != incumbent:
                pointwise[slot - 1], pointwise[winner] = pointwise[winner], pointwise[slot - 1]
            # Adding a positive at an allowed slot cannot lower binary-label AP.
            # Thus, if its incumbent is uncredited, take any available positive.
            if incumbent not in positives:
                available = next((i for i in tail_indices if ids[i] in positives), None)
                if available is not None:
                    ideal[slot - 1], ideal[available] = ideal[available], ideal[slot - 1]
        if len(set(pointwise)) != 44 or set(pointwise) != set(base) or len(set(ideal)) != 44:
            raise ValueError("Invalid full permutation")
        ideal_ap = ap(ideal, positives)
        if abs(ideal_ap - oracle[source["query_id"]]["label_oracle_ap10"]) > 1e-12:
            raise ValueError("Independent analytical capacity and enumerated result disagree")
        values = {"original20": ap(base, positives), "same_slot_pointwise": ap(pointwise, positives), "label_oracle": ideal_ap}
        for k in [44, 50]:
            values[f"original{k}"] = ap([ids[i] for i in sorted(range(k), key=lambda i: (-scores[i], i))], positives)
        results.append({"query_id": source["query_id"], "intent_id": source["intent_id"], **values})
    families = defaultdict(list)
    for row in results:
        families[row["intent_id"]].append(row)
    if len(families) != 36 or any(len(v) != 6 for v in families.values()):
        raise ValueError("Need all36 complete DEV families")
    methods = ["original20", "original44", "original50", "same_slot_pointwise", "label_oracle"]
    summaries = {m: {"mean_ap10": sum(r[m] for r in results) / 216,
                     "worst_wording_ap10": sum(min(r[m] for r in family) for family in families.values()) / 36}
                 for m in methods}
    result = {
        "scope": "POSTHOC DEV-ONLY CACHED POINTWISE CONTROLS AND CAPACITY AUDIT; NOT GCA MODEL PERFORMANCE",
        "independent_capacity_audit": "PASS",
        "independent_capacity_method": "Binary-positive AP monotonicity, selecting an available positive only at an uncredited mutable slot; not 729-way enumeration",
        "inputs": 216, "families": 36, "summaries": summaries,
        "new_model_inference_performed": False,
        "uses_heldout_or_supplemental_inputs": False,
        "comparative_scores_synthesized": False,
        "source_artifacts": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)}
                             for p in [manifest_path, scores_path, capacity_path, Path(__file__).resolve()]],
        "per_query": results,
    }
    output = ROOT / "results/promotion_planning/gca_pointwise_controls.json"
    content = json.dumps(result, indent=2) + "\n"
    if output.exists() and output.read_text() != content:
        raise ValueError("Refusing incompatible overwrite")
    output.write_text(content)
    print(json.dumps({"independent_capacity_audit": "PASS", "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
