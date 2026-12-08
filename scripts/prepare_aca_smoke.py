#!/usr/bin/env python3
"""Freeze a two-family DEVELOPMENT-only ACA comparative-inference smoke panel.

Selection uses hash(seed:intent_id), not quality outcomes. Existing original30
scores are real cached development evidence; no comparative result is fabricated.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from anchored_comparative_admission import ACAConfig, CRITERIA, ORDERS, make_plan


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def write_exact(path, content):
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f"Refusing incompatible overwrite of ACA preparation artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/aca_smoke")
    parser.add_argument("--seed", default="aca-smoke-v1")
    args = parser.parse_args()
    out = args.output.resolve()
    expanded_path = ROOT / "results/breadth_development/coverage/top100_manifest.jsonl"
    scores_path = ROOT / "results/breadth_development/rankings.jsonl"
    records = {r["query_id"]: r for r in rows(expanded_path)}
    scores = {r["query_id"]: r for r in rows(scores_path)}
    if len(records) != 216 or set(records) != set(scores):
        raise ValueError("Require the exact complete cached development panel")
    families = sorted({r["intent_id"] for r in records.values()})
    if len(families) != 36 or any(r["split"] != "development" for r in records.values()):
        raise ValueError("No held-out or supplemental inputs are allowed")
    selection_key = lambda x: (hashlib.sha256((args.seed + ":" + x).encode()).hexdigest(), x)
    selected = sorted(families, key=selection_key)[:2]
    chosen = sorted((r for r in records.values() if r["intent_id"] in selected), key=lambda r: r["query_id"])
    if len(chosen) != 12 or any(sum(r["intent_id"] == f for r in chosen) != 6 for f in selected):
        raise ValueError("Require exactly two complete six-wording families")
    config = ACAConfig()
    plans, inputs = [], []
    for source in chosen:
        qid = source["query_id"]
        cached = scores[qid]
        if source["candidate_ids"][:50] != cached["candidate_ids"]:
            raise ValueError("Expanded candidates and actual original-only score cache differ")
        plan = make_plan(qid, source["candidate_ids"][:30], cached["original_scores"][:30], config)
        plans.append({**plan.to_mapping(),
                      **{k: source[k] for k in ("intent_id", "reference_group", "reference_signature",
                                                "reference_image", "instruction")},
                      "positives": source["positives"], "negatives": source["negatives"]})
        for proposal in plan.nominations:
            for criterion in CRITERIA:
                for order in ORDERS:
                    inputs.append({
                        **{k: source[k] for k in ("query_id", "intent_id", "reference_group",
                                                   "reference_signature", "reference_image", "instruction")},
                        **proposal.to_mapping(),
                        "challenger_image": source["candidate_images"][proposal.challenger_id],
                        "incumbent_image": source["candidate_images"][proposal.incumbent_id],
                        "criterion": criterion, "order": order,
                    })
    artifacts = [expanded_path, scores_path, Path(__file__).resolve(),
                 ROOT / "src/anchored_comparative_admission.py"]
    sources = [{"path": str(p), "sha256": sha(p)} for p in artifacts]
    selection = {
        "role": "DEVELOPMENT_ONLY_EXECUTION_SMOKE_NOT_CONFIRMATORY_EVALUATION",
        "selection_seed": args.seed,
        "selection_rule": "First2developmentintentIDs by SHA256(seed + ':' + intent_id); retain all6wordings",
        "selected_intent_ids": selected,
        "query_ids": [r["query_id"] for r in chosen],
        "relative_model_outputs_previously_observed": False,
        "source_artifacts": sources,
    }
    manifest = {
        "study": "aca-fixed-slot-v1-development-smoke", "split": "development",
        "selection_seed": args.seed, "selected_intent_ids": selected,
        "query_ids": selection["query_ids"], "query_count": 12, "family_count": 2,
        "controller_config": asdict(config), "queries": plans,
        "expected_judgments": len(inputs), "proposal_count": len(inputs) // 4,
        "pointwise_scores_reused": 12 * 30,
        "max_logical_ranking_prompts_per_query": 42,
        "max_logical_image_slots_per_query": 96,
        "pairwise_calls_are_not_pointwise_cost_equivalents": True,
        "label_mass_guard_role": "Answer-format concentration, not relevance calibration",
        "source_artifacts": sources,
        "scope": "Actual comparative-model collection will be a tiny smoke only. Original scores are real cached development data. No independent validation or population interval is claimed.",
    }
    write_exact(out / "selection.json", (json.dumps(selection, indent=2) + "\n").encode())
    write_exact(out / "manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    write_exact(out / "inputs.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in inputs).encode())
    print(json.dumps({"output": str(out), "queries": 12, "families": selected,
                      "proposals": len(inputs) // 4, "comparative_prompts": len(inputs),
                      "new_physical_image_slots": 3 * len(inputs),
                      "proposals_per_query": {p["query_id"]: len(p["proposals"]) for p in plans}}, indent=2))


if __name__ == "__main__":
    main()
