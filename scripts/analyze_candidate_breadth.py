#!/usr/bin/env python3
"""Analyze the prespecified original50 DEVELOPMENT breadth experiment.

Old model outputs and frozen analyses remain read-only. This script requires
complete real new-candidate scores and their validated merge provenance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from budgeted_cir import (
    CachedQuery, aggregate_intents, average_precision_at_k,
    paired_group_bootstrap, rerank, summarize,
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def keyed(rows):
    result = {}
    for row in rows:
        if row["query_id"] in result:
            raise ValueError("Duplicate query ID")
        result[row["query_id"]] = row
    return result


def dump(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(ranking, candidates, positives, negatives):
    if len(set(candidates)) != len(candidates) or set(ranking) != set(candidates):
        raise ValueError("Ranking must preserve all unique candidates")
    if len(ranking) != len(candidates) or len(ranking) < 10:
        raise ValueError("Incomplete candidate ranking")
    top = ranking[:10]
    hits = len(set(candidates) & positives)
    return {
        "ap10": average_precision_at_k(ranking, positives, 10),
        "explicit_negative_rate10": sum(x in negatives for x in top) / 10,
        "unjudged_rate10": sum(x not in positives and x not in negatives for x in top) / 10,
        "shortlist_hit": float(hits > 0),
        "shortlist_positive_recall": hits / len(positives),
        "shortlist_ap10_ceiling": min(10, hits) / min(10, len(positives)),
    }


def verify_protocol(protocol_path):
    protocol = json.loads(protocol_path.read_text())
    sidecar = protocol_path.with_suffix(".sha256")
    if not sidecar.is_file() or sidecar.read_text().split()[0] != sha(protocol_path):
        raise ValueError("Protocol digest missing or mismatched")
    for item in protocol["source_artifacts"]:
        p = Path(item["path"])
        if not p.is_absolute():
            p = ROOT / p
        if sha(p) != item["sha256"]:
            raise ValueError(f"Prescore source changed: {p}")
    return protocol


def make_figure(out, summaries, contrasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Retrieval20", "Original20", "Disagreement50", "Original50"]
    names = ["retrieval20", "original20", "disagreement50", "original50"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for metric, marker, label in [
        ("mean_ap10", "o", "Mean AP@10"),
        ("worst_wording_ap10", "s", "Worst-wording AP@10"),
    ]:
        axes[0].plot(range(4), [100 * summaries[p][metric] for p in names],
                     marker=marker, label=label)
    axes[0].set_xticks(range(4), labels, rotation=25, ha="right")
    axes[0].set_ylabel("AP@10 (%)")
    axes[0].legend(frameon=False)
    for i, control in enumerate(["original20", "disagreement50"]):
        row = contrasts[f"original50_minus_{control}"]["mean_ap10"]
        axes[1].hlines(i, *[100 * x for x in row["ci95"]])
        axes[1].plot(100 * row["difference"], i, "o")
    axes[1].axvline(0, color="0.5", linewidth=0.8)
    axes[1].set_yticks([0, 1], ["Breadth50 − original20", "Breadth50 − disagreement50"])
    axes[1].set_xlabel("Mean AP difference (percentage points)")
    axes[1].set_title("Paired nominal 95% development intervals")
    fig.suptitle("Breadth versus repetition | 36 development families, 216 inputs\n"
                 "Frozen Qwen; original-only checks; public labels; no fresh validation", fontsize=11)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"breadth_results.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/breadth_development")
    parser.add_argument("--new-scores", type=Path)
    parser.add_argument("--merge-provenance", type=Path)
    args = parser.parse_args()
    out = args.directory.resolve()
    protocol_path = out / "protocol.json"
    protocol = verify_protocol(protocol_path)
    new_path = args.new_scores or out / "novel_scores.jsonl"
    provenance_path = args.merge_provenance or new_path.with_suffix(new_path.suffix + ".provenance.json")
    provenance = json.loads(provenance_path.read_text())
    if provenance.get("merged_cache_sha256") != sha(new_path):
        raise ValueError("Unvalidated or stale new-candidate merge")
    if provenance.get("actual_judgment_count") != 6480 or provenance.get("input_count") != 216:
        raise ValueError("Need all 6,480 actual new judgments for 216 development inputs")
    if provenance.get("protocol_sha256") != sha(protocol_path):
        raise ValueError("Merged scores belong to a different protocol")
    baseline_path = ROOT / "results/development_full/model_scores.jsonl"
    originals = keyed(read_rows(baseline_path))
    queries = [CachedQuery.from_mapping(row) for row in originals.values()]
    if (len(queries) != 216 or len({q.intent_id for q in queries}) != 36
            or len({q.reference_group for q in queries}) != 36):
        raise ValueError("Need unchanged complete development cohort")
    expanded = keyed(read_rows(out / "coverage/top100_manifest.jsonl"))
    new = keyed(read_rows(new_path))
    if set(originals) != set(expanded) or set(originals) != set(new):
        raise ValueError("Candidate inputs or new outputs omit intended queries")
    policies = ["retrieval20", "original20", "disagreement50", "retrieval50", "original50"]
    by_policy = {p: {} for p in policies}
    query_rows, ranking_rows, diagnostics = [], [], []
    for q in queries:
        old = originals[q.query_id]
        e, n = expanded[q.query_id], new[q.query_id]
        candidates = e["candidate_ids"][:50]
        if len(candidates) != 50 or len(set(candidates)) != 50:
            raise ValueError("Need 50 unique candidates")
        if candidates[:20] != list(q.candidate_ids) or n["candidate_ids"] != candidates[20:]:
            raise ValueError("Old top20 or newly scored ranks21–50 changed")
        if (n["intent_id"] != q.intent_id or n["reference_group"] != q.reference_group
                or len(n["scores"]) != 30 or set(e["positive_candidates"]) != q.positives
                or set(e["negative_candidates"]) != q.negatives):
            raise ValueError("Score identity, source labels, or width mismatch")
        if any(isinstance(p, bool) or not isinstance(p, (float, int))
               or not math.isfinite(p) or not 0 <= p <= 1 for p in n["scores"]):
            raise ValueError("Invalid actual new score")
        scores = [v[0] for v in old["scores"]] + n["scores"]
        order = sorted(range(50), key=lambda i: (-scores[i], i))
        rankings = {
            "retrieval20": list(q.candidate_ids),
            "original20": list(rerank(q, "original").ranking),
            "disagreement50": list(rerank(q, "disagreement").ranking),
            "retrieval50": candidates,
            "original50": [candidates[i] for i in order],
        }
        for policy, ranking in rankings.items():
            pool = candidates if policy in {"retrieval50", "original50"} else list(q.candidate_ids)
            m = metrics(ranking, pool, q.positives, q.negatives)
            by_policy[policy][q.query_id] = m
            query_rows.append({"query_id": q.query_id, "intent_id": q.intent_id,
                               "reference_group": q.reference_group, "policy": policy, **m})
        top_new = [x for x in rankings["original50"][:10] if x not in q.candidate_ids]
        diagnostics.append({
            "query_id": q.query_id, "intent_id": q.intent_id,
            "reference_group": q.reference_group,
            "known_positives_top20": len(set(q.candidate_ids) & q.positives),
            "known_positives_top50": len(set(candidates) & q.positives),
            "new_candidates_in_final_top10": len(top_new),
            "new_known_positives_in_final_top10": sum(x in q.positives for x in top_new),
            "new_explicit_negatives_in_final_top10": sum(x in q.negatives for x in top_new),
            "new_unjudged_in_final_top10": sum(x not in q.positives and x not in q.negatives for x in top_new),
            "ap10_delta_vs_original20": by_policy["original50"][q.query_id]["ap10"]
                                       - by_policy["original20"][q.query_id]["ap10"],
        })
        ranking_rows.append({"query_id": q.query_id, "candidate_ids": candidates,
                             "original_scores": scores, "rankings": rankings})
    intents = {p: aggregate_intents(queries, m) for p, m in by_policy.items()}
    summaries = {p: summarize(m) for p, m in intents.items()}
    old_replay = json.loads((ROOT / "results/development_full/policy_comparison.json").read_text())
    for fresh, old in [("original20", "original"), ("disagreement50", "disagreement"), ("retrieval20", "retrieval")]:
        for metric in ["mean_ap10", "worst_wording_ap10", "ap10_range", "explicit_negative_rate10", "unjudged_rate10"]:
            if abs(summaries[fresh][metric] - old_replay["policies"][old]["summary"][metric]) > 1e-12:
                raise ValueError("Historical baseline arithmetic was not recovered exactly")
    contrasts = {
        f"original50_minus_{control}": {
            metric: paired_group_bootstrap(intents["original50"], intents[control], metric,
                                           protocol["bootstrap_replicates"], protocol["seed"])
            for metric in ["mean_ap10", "worst_wording_ap10"]
        } for control in ["original20", "disagreement50"]
    }
    primary = contrasts["original50_minus_original20"]
    checks = {
        "mean_point_gain_at_least_one_pp": primary["mean_ap10"]["difference"] >= .01,
        "worst_wording_point_not_lower": primary["worst_wording_ap10"]["difference"] >= 0,
        "mean_nominal_ci_lower_strictly_positive": primary["mean_ap10"]["ci95"][0] > 0,
    }
    gate = all(checks.values())
    counts = {name: sum(test(d) for d in diagnostics) for name, test in {
        "inputs_helped": lambda d: d["ap10_delta_vs_original20"] > 0,
        "inputs_harmed": lambda d: d["ap10_delta_vs_original20"] < 0,
        "inputs_unchanged": lambda d: d["ap10_delta_vs_original20"] == 0,
        "zero_positive_top20_inputs": lambda d: d["known_positives_top20"] == 0,
        "zero_positive_top20_recovered_in_top50": lambda d: d["known_positives_top20"] == 0 and d["known_positives_top50"] > 0,
    }.items()}
    budgets = {"retrieval20": 0, "retrieval50": 0, "original20": 20,
               "disagreement50": 50, "original50": 50}
    summary_rows = [{"policy": p, "logical_checks_per_input": budgets[p], **s}
                    for p, s in summaries.items()]
    result = {
        "study_type": "PRESPECIFIED_EXPLORATORY_DEVELOPMENT_BREADTH_STUDY",
        "query_count": 216, "families": 36, "reference_components": 36,
        "fresh_validation": False, "old_heldout_inputs_used": False,
        "new_physical_judgments": 6480, "reused_original_judgments": 4320,
        "protocol_sha256": sha(protocol_path), "new_score_cache_sha256": sha(new_path),
        "old_development_cache_sha256": sha(baseline_path),
        "analysis_script_sha256": sha(Path(__file__)),
        "summaries": summaries, "contrasts": contrasts,
        "advancement_gate_checks": checks, "advancement_gate_met": gate,
        "diagnostic_counts": counts,
        "diagnostic_promotions": {k: sum(d[k] for d in diagnostics) for k in [
            "new_candidates_in_final_top10", "new_known_positives_in_final_top10",
            "new_explicit_negatives_in_final_top10", "new_unjudged_in_final_top10"]},
        "scope": "Exploratory development only. Selected public-label cohort and realized frozen scores; old top20 originals reused exactly. Nominal component-bootstrap intervals omit annotation and numerical rerun uncertainty. Worst-wording point gate is not a formal no-loss or noninferiority guarantee. Fresh validation is required before generalization claims. Generation/review are absent from original-only breadth; per-policy deployment latency is unmeasured.",
    }
    write_csv(out / "policy_metrics.csv", summary_rows)
    write_csv(out / "per_query_policy_metrics.csv", query_rows)
    write_csv(out / "per_family_policy_metrics.csv", [
        {"policy": p, "intent_id": intent, **row}
        for p, families in intents.items() for intent, row in families.items()])
    write_csv(out / "candidate_breadth_diagnostics.csv", diagnostics)
    (out / "rankings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ranking_rows))
    dump(out / "analysis_summary.json", result)
    dump(out / "advancement_decision.json", {
        "protocol_sha256": sha(protocol_path), "checks": checks,
        "advancement_gate_met": gate, "fresh_validation_completed": False,
        "role": "Choose whether to advance breadth to fresh validation; not confirmatory success"})
    make_figure(out, summaries, contrasts)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
