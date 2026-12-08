#!/usr/bin/env python3
"""Explicitly POST HOC exploratory D50-versus-original20 development contrast.

This supplemental comparison does not alter the prespecified equal-budget
hypothesis, use held-out inputs, or run any model.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from budgeted_cir import paired_group_bootstrap
from analyze_model_pilot import dump, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=ROOT / "results/development_full")
    p.add_argument("--report", type=Path, default=ROOT / "research/development_full_results.md")
    args = p.parse_args()
    source = args.directory / "policy_comparison.json"
    score = args.directory / "model_scores.jsonl"
    replay = json.loads(source.read_text())
    if (replay.get("evidence_type") != "cached_model_scores" or
            replay.get("query_count") != 216 or replay.get("cache_sha256") != sha256(score)):
        raise ValueError("A complete, matching actual 216-input development replay is required")
    first = replay["policies"]["disagreement"]["intent_metrics"]
    second = replay["policies"]["original"]["intent_metrics"]
    if len(first) != 36 or {r["reference_group"] for r in first.values()} != {r["reference_group"] for r in second.values()}:
        raise ValueError("Expected the same 36 reference groups in both policies")
    contrasts = {metric: paired_group_bootstrap(first, second, metric, 2000, 586)
                 for metric in ("mean_ap10", "worst_wording_ap10")}
    result = {"analysis_type": "POST_HOC_EXPLORATORY_COST_COMPARISON",
        "comparison": "disagreement50_minus_original20", "declared_after_primary_results": True,
        "cache_sha256": replay["cache_sha256"], "inputs": 216, "families": 36,
        "reference_groups": 36, "heldout_inputs_used": False,
        "logical_verifier_calls": {"disagreement":50, "original":20, "ratio":2.5},
        "contrasts": contrasts, "analysis_script_sha256":sha256(Path(__file__)),
        "scope": "Secondary descriptive development analysis, separate from the prespecified equal-budget comparisons. Intervals are conditional on this cohort, released labels, reviewed panel and realized score cache; no multiplicity correction. Generation and untimed review are excluded from the logical call ratio. Intervals crossing zero do not establish equivalence or noninferiority."}
    dump(args.directory / "posthoc_cost_comparison.json", result)
    marker = "\n## Post hoc exploratory cost comparison\n"
    text = args.report.read_text().split(marker)[0].rstrip() + "\n"
    text += marker + "\nThis supplemental analysis was added after inspection of the primary equal-budget results and is separate from them. Disagreement uses 50 logical verifier judgments per input versus 20 for the original-only reranker: 2.5 times as many judgments, excluding generation and untimed review.\n\n"
    for metric, row in contrasts.items():
        lo, hi = row["ci95"]
        text += f"For {metric}, D minus original-only is {100*row['difference']:.3f} percentage points, with an exploratory paired 95% reference-cluster bootstrap interval [{100*lo:.3f}, {100*hi:.3f}].\n\n"
    text += "These small point gains have uncertain benefits on this development cohort; the intervals do not establish equivalence or noninferiority. Details are in `posthoc_cost_comparison.json`.\n"
    args.report.write_text(text)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
