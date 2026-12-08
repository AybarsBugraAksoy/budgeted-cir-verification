#!/usr/bin/env python3
"""Freeze full-development inputs and sources before the1,224 new contexts."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gca_development_io as io


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def check_preserved():
    for name in ("breadth_development", "breadth_fresh", "aca_smoke", "gca_smoke"):
        protocol = ROOT / "results" / name / "protocol.json"
        for item in json.loads(protocol.read_text())["source_artifacts"]:
            path = Path(item["path"])
            path = path if path.is_absolute() else ROOT / path
            if sha(path) != item["sha256"]:
                raise ValueError(f"Historical protocol-bound source changed: {path}")
    for name, digest in json.loads((ROOT / "results/heldout_full/analysis_plan.json").read_text())["frozen_files"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Original controlled-study source changed")
    for item in json.loads((ROOT / "results/project_artifact_validation.json").read_text())["artifacts"].values():
        if sha(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("Historical empirical/report artifact changed")
    record = json.loads((ROOT / "results/gca_architecture/research_report_validation.json").read_text())
    if (sha(ROOT / record["pdf"]) != record["pdf_sha256"]
            or sha(ROOT / "research/aca_research_and_architecture.md") != record["source_sha256"]):
        raise ValueError("Historical GCA research snapshot changed")


def main():
    folder = ROOT / "results/gca_development"
    path = folder / "protocol.json"
    if path.exists():
        expected = path.with_suffix(".sha256").read_text().split()[0]
        io.verify_protocol(path, expected)
        check_preserved()
        print(expected)
        return
    if list((folder / "shards").glob("shard_*/setwise_scores.jsonl*")):
        raise ValueError("Cannot create a fresh freeze after new collection artifacts exist")
    check_preserved()
    manifest, contexts, _ = io.validate_central(folder)
    plan_path = folder / "analysis_plan.json"
    plan = json.loads(plan_path.read_text())
    integrity_path = folder / "model_integrity.json"
    integrity = json.loads(integrity_path.read_text())
    if (integrity["status"] != "PASS" or integrity["file_count"] != 14
            or integrity["revision"] != "cc594898137f460bfe9f0759e9844b3ce807cfb5"
            or integrity["reference_sha256"] != sha(ROOT / integrity["reference_path"])
            or integrity["verification_source_sha256"] != sha(ROOT / "scripts/verify_gca_model_integrity.py")):
        raise ValueError("Actual checkpoint verification is absent or stale")
    if (len(contexts) != 1296 or manifest["new_contexts"] != 1224
            or plan["bootstrap"]["replicates"] != 10000
            or plan["advancement"]["numeric_tolerance"] != 1e-12):
        raise ValueError("Full study or analysis contract changed")
    test_log = folder / "runtime_audit/pre_inference_tests.log"
    match = re.search(r"Ran (\d+) tests.*\n\nOK\s*$", test_log.read_text(), re.S)
    if not match or int(match.group(1)) < 170:
        raise ValueError("Require the complete pre-inference integrity suite")
    names = [
        "research/gca_development_plan.md", "research/gca_development_analysis_spec.md",
        "src/gca_development_io.py", "src/grouped_setwise_admission.py", "src/gca_verifier.py",
        "src/budgeted_cir.py", "scripts/run_local_verifier.py", "prompts/gca_setwise_v1.json",
        "scripts/prepare_gca_development.py", "scripts/run_gca_development.py",
        "scripts/merge_gca_development.py", "scripts/analyze_gca_development.py",
        "scripts/audit_gca_development.py", "scripts/freeze_gca_development.py",
        "scripts/verify_gca_model_integrity.py", "scripts/slurm/gca_development.sbatch",
        "results/model_pilot/model_checksums.json", "results/gca_development/model_integrity.json",
        "results/gca_development/analysis_plan.json", "results/gca_development/manifest.json",
        "results/gca_development/inputs.jsonl", "results/gca_development/all_images.json",
        "results/gca_development/runtime_audit/pre_inference_tests.log",
        "results/breadth_development/coverage/top100_manifest.jsonl",
        "results/breadth_development/rankings.jsonl", "results/development_full/model_scores.jsonl",
        "results/full_gallery/fullgallery_manifest.jsonl",
        "results/development_full/shards/shard_0/model_scores.jsonl.provenance.json",
        "scripts/audit_gca_smoke_corrected.py",
    ]
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT / "tests").glob("test_gca_development*.py"))]
    if len(list((ROOT / "tests").glob("test_gca_development*.py"))) < 3:
        raise ValueError("Require collector, analysis and independent-auditor integrity tests")
    names += [f"results/gca_smoke/{name}" for name in (
        "protocol.json", "protocol.sha256", "manifest.json", "inputs.jsonl", "setwise_scores.jsonl",
        "setwise_scores.jsonl.judgments.jsonl", "setwise_scores.jsonl.batches.jsonl",
        "setwise_scores.jsonl.provenance.json", "setwise_scores.jsonl.summary.json",
        "analysis_summary.json", "independent_audit.json", "audit_utf8_amendment.json")]
    for shard in manifest["shards"]:
        names += [str(Path(shard[field]).relative_to(ROOT)) for field in ("manifest_path", "inputs_path")]
    paths = sorted({(ROOT / name).resolve() for name in names}, key=str)
    sources = [{"path": str(p), "sha256": sha(p)} for p in paths]
    protocol = {
        "schema_version": 1, "study": "GCA_FIXED_SETTING_FULL_DEVELOPMENT_V1",
        "created_utc": datetime.now(timezone.utc).isoformat(), "document_date": "2026-11-23",
        "split": "development", "query_count": 216, "family_count": 36, "reference_component_count": 36,
        "expected_total_contexts": 1296, "expected_reused_contexts": 72, "expected_new_contexts": 1224,
        "new_query_count": 204, "sensitivity_family_count": 34, "shards": 4,
        "controller_config": manifest["controller_config"],
        "analysis_plan_sha256": sha(plan_path), "model_integrity_sha256": sha(integrity_path),
        "model_id": integrity["model"], "model_revision": integrity["revision"],
        "model_dtype": "bfloat16", "attention_implementation": "sdpa", "seed": 586,
        "batch_size": 1, "min_pixels": 200704, "max_pixels": 401408, "max_input_tokens": 8192,
        "pre_inference_tests_passed": int(match.group(1)),
        "source_artifacts": sources,
        "frozen_before_remaining_204_GCA_outputs": True,
        "pilot_12_GCA_outputs_previously_observed": True,
        "all_216_public_labels_and_pointwise_results_previously_used_in_development": True,
        "untouched_validation_or_population_confirmation": False,
        "threshold_route_prompt_model_tuning_on_new_outputs_allowed": False,
        "budget_per_input": {"ranking_prompts": 26, "image_presentations": 100, "distinct_candidates": 44},
        "physical_new_collection": {"setwise_prompts": 1224, "image_presentations": 12240},
        "scope": "Local pre-new-inference development advancement protocol. Original pilot records and all historical frozen artifacts preserved. No external preregistration, independent confirmation or safety guarantee.",
    }
    path.write_text(json.dumps(protocol, indent=2) + "\n")
    digest = sha(path)
    path.with_suffix(".sha256").write_text(digest + "  protocol.json\n")
    print(digest)


if __name__ == "__main__":
    main()
