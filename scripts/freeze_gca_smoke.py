#!/usr/bin/env python3
"""Freeze the execution-only GCA probe once all new sources are ready.

Existing freezes are verified rather than silently replaced. This is a local
source/protocol record, not an externally preregistered confirmation study.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from grouped_setwise_admission import GCAPlan, GCAConfig
from dataclasses import asdict


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    folder = ROOT / "results/gca_smoke"
    path = folder / "protocol.json"
    if path.exists():
        expected = path.with_suffix(".sha256").read_text().split()[0]
        if sha(path) != expected:
            raise ValueError("Existing GCA protocol digest mismatch")
        for item in json.loads(path.read_text())["source_artifacts"]:
            if sha(Path(item["path"])) != item["sha256"]:
                raise ValueError("Frozen GCA source changed")
        print(expected)
        return
    if list(folder.glob("setwise_scores.jsonl*")):
        raise ValueError("Cannot create a fresh protocol after collection artifacts exist")
    manifest = json.loads((folder / "manifest.json").read_text())
    contexts = [json.loads(line) for line in (folder / "inputs.jsonl").read_text().splitlines() if line.strip()]
    if (manifest["query_count"] != 12 or manifest["family_count"] != 2
            or manifest["expected_judgments"] != 72 or len(contexts) != 72):
        raise ValueError("Wrong GCA runtime-probe panel")
    for query in manifest["queries"]:
        plan = GCAPlan.from_mapping(query)
        if plan.config != GCAConfig():
            raise ValueError("Only frozen two-order default GCA configuration is allowed")
    names = [
        "research/gca_pilot_plan.md", "src/grouped_setwise_admission.py", "src/gca_verifier.py",
        "scripts/prepare_gca_smoke.py", "scripts/run_gca_setwise_pilot.py",
        "scripts/analyze_gca_smoke.py", "scripts/audit_gca_smoke_independent.py",
        "scripts/freeze_gca_smoke.py", "scripts/slurm/gca_smoke.sbatch", "prompts/gca_setwise_v1.json",
        "tests/test_grouped_setwise_admission.py", "tests/test_gca_verifier.py",
        "tests/test_gca_smoke_analysis.py", "tests/test_gca_independent_audit.py",
        "results/gca_smoke/manifest.json", "results/gca_smoke/inputs.jsonl",
        "scripts/run_local_verifier.py", "src/budgeted_cir.py",
        "results/development_full/model_scores.jsonl",
        "results/development_full/shards/shard_0/model_scores.jsonl.provenance.json",
        "results/breadth_development/coverage/top100_manifest.jsonl",
        "results/breadth_development/rankings.jsonl", "results/full_gallery/fullgallery_manifest.jsonl",
        "results/aca_smoke/selection.json", "results/promotion_planning/gca_grouped_capacity.json",
        "results/promotion_planning/gca_pointwise_controls.json",
    ]
    sources = [{"path": str(ROOT / name), "sha256": sha(ROOT / name)} for name in names]
    protocol = {
        "study": "GCA_development_execution_and_behavior_probe",
        "created_utc": datetime.now(timezone.utc).isoformat(), "split": "development",
        "purpose": "Real ten-image inference, controller behavior and cost diagnostic; no confirmatory AP success claim",
        "expected_queries": 12, "expected_families": 2, "expected_groups": 36,
        "expected_comparisons": 72, "new_physical_image_presentations": 720,
        "cached_original_pointwise_scores_reused": 240,
        "selection_seed": "aca-smoke-v1", "config": asdict(GCAConfig()),
        "target_slots": [1, 5, 10], "challenger_rank_groups": [[21, 28], [29, 36], [37, 44]],
        "orders": ["forward", "reverse"], "labels": list("ABCDEFGHI") + ["U"],
        "acceptance": "Average identity-mapped conditional ten-label support; unique challenger wins with margin at least0; both actual format guards must pass",
        "single_order_U_or_winner_disagreement_is_veto": False,
        "ranking_update": "At most3 disjoint exact swaps against original compared incumbents; no protected prefix",
        "budget_per_query": {"model_prompts": 26, "image_presentations": 100, "distinct_candidates": 44},
        "confirmatory_population_AP_or_noninferiority_guarantee": False,
        "population_confidence_intervals": False,
        "descriptive_metrics": ["mean_AP10", "observed_worst_wording_AP10", "same_pool_and_same_slot_controls",
                                "known_AP_help_harm", "negative_unjudged_exposure", "order_and_format_behavior", "actual_runtime_and_tokens"],
        "frozen_model": "Qwen/Qwen2.5-VL-7B-Instruct",
        "model_revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "dtype": "bfloat16", "attention_implementation": "sdpa", "seed": 586,
        "batch_size": 1, "min_pixels": 200704, "max_pixels": 401408, "max_input_tokens": 8192,
        "source_artifacts": sources,
    }
    path.write_text(json.dumps(protocol, indent=2) + "\n")
    digest = sha(path)
    path.with_suffix(".sha256").write_text(digest + "  protocol.json\n")
    print(digest)


if __name__ == "__main__":
    main()
