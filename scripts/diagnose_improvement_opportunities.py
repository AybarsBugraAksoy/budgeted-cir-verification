#!/usr/bin/env python3
"""Posthoc, fixed-diagnostic analysis of cached CIR coverage and ranking errors."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/improvement_directions"
TOLERANCE = 1e-12


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mean(values):
    return math.fsum(values) / len(values)


def category(candidate, positives, negatives):
    return "known_positive" if candidate in positives else "explicit_negative" if candidate in negatives else "unjudged"


def measure(ranking, positives, negatives):
    hits = 0
    contributions = []
    for rank, candidate in enumerate(ranking[:10], 1):
        if candidate in positives:
            hits += 1
            contributions.append(hits / rank)
    return {"ap10": math.fsum(contributions) / min(10, len(positives)),
            "known_positive_count10": hits,
            "explicit_negative_count10": sum(candidate in negatives for candidate in ranking[:10]),
            "unjudged_count10": sum(candidate not in positives and candidate not in negatives for candidate in ranking[:10]),
            "top1_category": category(ranking[0], positives, negatives)}


def compare(left, right):
    return "helped" if right > left + TOLERANCE else "harmed" if right < left - TOLERANCE else "neutral"


def stable_order(scores):
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def ties(scores):
    counts = Counter(scores)
    ordered = sorted(scores, reverse=True)
    return {"has_any_exact_score_tie": len(counts) < len(scores),
            "duplicate_score_entries": len(scores) - len(counts),
            "has_tied_maximum_support": counts[max(scores)] > 1,
            "sorted_rank10_equals_rank11": ordered[9] == ordered[10]}


def run_cohort(rows, complete_wordings):
    records = []
    rankings_by_query = {}
    require(len({row["query_id"] for row in rows}) == len(rows), "Duplicate query IDs")
    component_sizes = Counter(row["component_id"] for row in rows)
    require(all(n == (6 if complete_wordings else 1) for n in component_sizes.values()), "Incomplete components")
    for row in sorted(rows, key=lambda item: item["query_id"]):
        ids, scores = row["candidate_ids"], row["original_scores"]
        positives, negatives = set(row["positives"]), set(row["negatives"])
        require(len(ids) == len(scores) == 50 and len(set(ids)) == 50, "Invalid cached pool")
        require(positives and not positives.intersection(negatives), "Invalid known annotation sets")
        require(all(isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1 for value in scores), "Invalid score")
        require(row["reference_signature"] not in ids, "Reference occurs as candidate")
        order50, order20 = stable_order(scores), stable_order(scores[:20])
        rank50 = {candidate_index: rank for rank, candidate_index in enumerate(order50, 1)}
        rrf = [1/(60+index+1) + 1/(60+rank50[index]) for index in range(50)]
        mean_rank = [-((index/49) + ((rank50[index]-1)/49))/2 for index in range(50)]
        rankings = {"retrieval": ids.copy(),
                    "original20": [ids[index] for index in order20],
                    "original50": [ids[index] for index in order50],
                    "rrf60_equal_weight50": [ids[index] for index in stable_order(rrf)],
                    "equal_mean_normalized_rank50": [ids[index] for index in stable_order(mean_rank)]}
        metrics = {name: measure(ranking, positives, negatives) for name, ranking in rankings.items()}
        for depth in (20, 50):
            cached = row["actions"][str(depth)]
            measured = metrics[f"original{depth}"]
            require(rankings[f"original{depth}"] == cached["ranking"], "Historical ranking mismatch")
            require(abs(measured["ap10"] - cached["ap10"]) <= TOLERANCE
                    and abs(measured["explicit_negative_count10"]/10 - cached["explicit_negative_rate10"]) <= TOLERANCE
                    and abs(measured["unjudged_count10"]/10 - cached["unjudged_rate10"]) <= TOLERANCE,
                    "Historical AP/exposure mismatch")
        p20 = len(positives.intersection(ids[:20])); p50 = len(positives.intersection(ids))
        group = "no_known_positive_top50" if p50 == 0 else "new_coverage_only" if p20 == 0 else "positive_already_top20"
        top20 = set(rankings["original20"][:10]); top50 = set(rankings["original50"][:10])
        gained, lost = top50-top20, top20-top50
        require(all(candidate in ids[20:] for candidate in gained), "Unexpected gain of old prefix candidate")
        record = {"query_id": row["query_id"], "component_id": row["component_id"],
                  "coverage_group": group, "known_positive_total": len(positives),
                  "known_positives_in_top20": p20, "known_positives_in_top50": p50,
                  "known_label_ceiling20": min(10, p20)/min(10, len(positives)),
                  "known_label_ceiling50": min(10, p50)/min(10, len(positives)),
                  "ap20_to_ap50_outcome": compare(metrics["original20"]["ap10"], metrics["original50"]["ap10"]),
                  "ap20_to_ap50_delta": metrics["original50"]["ap10"]-metrics["original20"]["ap10"],
                  "metrics": metrics, "score_ties20": ties(scores[:20]), "score_ties50": ties(scores),
                  "top10_turnover": {direction: {label: sum(category(candidate, positives, negatives) == label for candidate in candidates)
                                                 for label in ("known_positive", "explicit_negative", "unjudged")}
                                      for direction, candidates in (("gained_later_candidates", gained), ("lost_initial_candidates", lost))}}
        records.append(record)
        rankings_by_query[row["query_id"]] = rankings

    policies = list(records[0]["metrics"])
    summary = {"query_count": len(records), "component_count": len(component_sizes),
               "wordings_per_component": 6 if complete_wordings else 1,
               "ap20_to_ap50_counts": dict(Counter(record["ap20_to_ap50_outcome"] for record in records)),
               "policies": {}, "coverage_groups": {}, "exact_score_ties": {},
               "semantic_error_causes": "Undetermined: no image/instruction semantic annotation review was performed.",
               "top10_turnover": {}}
    for policy in policies:
        values = [record["metrics"][policy] for record in records]
        groups = defaultdict(list)
        for record in records:
            groups[record["component_id"]].append(record["metrics"][policy]["ap10"])
        summary["policies"][policy] = {"mean_ap10": mean([value["ap10"] for value in values]),
                "worst_wording_ap10": mean([min(values) for values in groups.values()]) if complete_wordings else None,
                "top1_public_label_counts": {label: sum(value["top1_category"] == label for value in values)
                                             for label in ("known_positive", "explicit_negative", "unjudged")},
                "top10_public_label_counts": {label: sum(value[field] for value in values)
                                             for label, field in (("known_positive", "known_positive_count10"),
                                                                  ("explicit_negative", "explicit_negative_count10"),
                                                                  ("unjudged", "unjudged_count10"))}}
    for group in ("no_known_positive_top50", "new_coverage_only", "positive_already_top20"):
        values = [record for record in records if record["coverage_group"] == group]
        summary["coverage_groups"][group] = {"query_count": len(values),
                "ap20_to_ap50_counts": dict(Counter(record["ap20_to_ap50_outcome"] for record in values)),
                "mean_ap20": mean([record["metrics"]["original20"]["ap10"] for record in values]) if values else None,
                "mean_ap50": mean([record["metrics"]["original50"]["ap10"] for record in values]) if values else None,
                "mean_ceiling20": mean([record["known_label_ceiling20"] for record in values]) if values else None,
                "mean_ceiling50": mean([record["known_label_ceiling50"] for record in values]) if values else None}
    for depth in (20, 50):
        values = [record[f"score_ties{depth}"] for record in records]
        summary["exact_score_ties"][str(depth)] = {field: sum(int(value[field]) for value in values) for field in values[0]}
        summary[f"mean_known_label_ceiling{depth}"] = mean([record[f"known_label_ceiling{depth}"] for record in records])
        summary[f"known_label_ceiling_minus_verifier{depth}"] = summary[f"mean_known_label_ceiling{depth}"] - summary["policies"][f"original{depth}"]["mean_ap10"]
        summary[f"queries_verifier{depth}_below_own_ceiling"] = sum(record["metrics"][f"original{depth}"]["ap10"] + TOLERANCE < record[f"known_label_ceiling{depth}"] for record in records)
    for direction in ("gained_later_candidates", "lost_initial_candidates"):
        summary["top10_turnover"][direction] = {label: sum(record["top10_turnover"][direction][label] for record in records)
                                               for label in ("known_positive", "explicit_negative", "unjudged")}
    summary["fixed_fusion_vs_original50"] = {policy: {"mean_ap_delta": summary["policies"][policy]["mean_ap10"]-summary["policies"]["original50"]["mean_ap10"],
            "input_counts": dict(Counter(compare(record["metrics"]["original50"]["ap10"], record["metrics"][policy]["ap10"]) for record in records))}
            for policy in ("rrf60_equal_weight50", "equal_mean_normalized_rank50")}
    return summary, records, rankings_by_query


def main():
    preparation = json.loads((ROOT / "results/adaptive_depth/preparation_summary.json").read_text())
    names = ["research/improvement_diagnostic_spec_2026_11_23.md", "scripts/diagnose_improvement_opportunities.py",
             "results/adaptive_depth/development_inputs.jsonl", "results/adaptive_depth/retrospective_supplement_inputs.jsonl",
             "results/adaptive_depth/preparation_summary.json", "results/adaptive_depth/protocol.json"]
    names += list(preparation["source_sha256"])
    before = {name: sha(ROOT/name) for name in sorted(set(names))}
    for name, expected in preparation["source_sha256"].items():
        require(before[name] == expected, f"Historical raw source changed: {name}")
    protocol = json.loads((ROOT / "results/adaptive_depth/protocol.json").read_text())
    for source in protocol["source_artifacts"]:
        require(sha(ROOT/source["path"]) == source["sha256"], f"Frozen source changed: {source['path']}")
    development, development_records, development_rankings = run_cohort(read_rows(ROOT / "results/adaptive_depth/development_inputs.jsonl"), True)
    supplement, supplement_records, supplement_rankings = run_cohort(read_rows(ROOT / "results/adaptive_depth/retrospective_supplement_inputs.jsonl"), False)
    after = {name: sha(ROOT/name) for name in before}
    require(before == after, "Read-only sources changed during diagnosis")
    result = {"status": "PASS", "document_date": "2026-11-23", "posthoc_after_source_outcomes_observed": True,
              "new_neural_judgments": 0, "new_fits": 0, "threshold_or_weight_search_performed": False,
              "supplement_previously_observed": True, "unknowns_are_confirmed_negatives": False,
              "diagnostic_role": "Fixed descriptive bottleneck/fusion diagnostics, not a validated improved method or timing evidence.",
              "development": development, "retrospective_supplement": supplement,
              "source_hashes_unchanged": True, "source_sha256": before}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "empirical_diagnosis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    (OUTPUT / "per_input_diagnosis.jsonl").write_text("".join(json.dumps({"cohort": name, **record}, ensure_ascii=False, allow_nan=False)+"\n"
        for name, records in (("development", development_records), ("retrospective_supplement", supplement_records)) for record in records))
    (OUTPUT / "fixed_fusion_rankings.jsonl").write_text("".join(json.dumps({"cohort": name, "query_id": qid, "rankings": rankings}, ensure_ascii=False, allow_nan=False)+"\n"
        for name, cohort in (("development", development_rankings), ("retrospective_supplement", supplement_rankings)) for qid, rankings in cohort.items()))
    print(json.dumps({"status": "PASS", "output": str(OUTPUT / "empirical_diagnosis.json"),
                      "source_hashes_unchanged": before == after}, indent=2))


if __name__ == "__main__":
    main()
