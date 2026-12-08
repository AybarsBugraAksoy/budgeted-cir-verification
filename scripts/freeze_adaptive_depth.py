#!/usr/bin/env python3
"""Freeze a locally specified retrospective depth study before adaptive fits."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    from freeze_gca_development import check_preserved
    check_preserved()
    historical_protocol = ROOT / "results/gca_development/protocol.json"
    if sha(historical_protocol) != historical_protocol.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Historical full GCA protocol changed")
    for item in json.loads(historical_protocol.read_text())["source_artifacts"]:
        p = Path(item["path"])
        if sha(p if p.is_absolute() else ROOT / p) != item["sha256"]:
            raise ValueError(f"Historical full GCA source changed: {p}")
    folder = ROOT / "results/adaptive_depth"
    path = folder / "protocol.json"
    if path.exists():
        expected = path.with_suffix(".sha256").read_text().split()[0]
        if sha(path) != expected:
            raise ValueError("Adaptive protocol changed")
        for item in json.loads(path.read_text())["source_artifacts"]:
            if sha(ROOT / item["path"]) != item["sha256"]:
                raise ValueError(f"Frozen source changed: {item['path']}")
        print(expected)
        return
    if any((folder / p).exists() for p in ("analysis.json", "nested_cv_predictions.jsonl", "final_model.json")):
        raise ValueError("Cannot create pre-fit freeze after adaptive outputs exist")
    tests = (folder / "pre_fit_tests.log").read_text()
    match = re.search(r"Ran (\d+) tests.*\n\nOK\s*$", tests, re.S)
    if not match or int(match.group(1)) < 220:
        raise ValueError("Require passing full historical and adaptive test suite before freeze")
    names = [
        "research/adaptive_depth_plan.md", "results/adaptive_depth/analysis_plan.json",
        "src/adaptive_depth_features.py", "src/adaptive_depth_router.py", "src/adaptive_depth_pipeline.py",
        "scripts/prepare_adaptive_depth.py", "scripts/evaluate_adaptive_depth.py",
        "scripts/audit_adaptive_depth.py", "scripts/freeze_adaptive_depth.py",
        "results/adaptive_depth/development_inputs.jsonl",
        "results/adaptive_depth/retrospective_supplement_inputs.jsonl",
        "results/adaptive_depth/preparation_summary.json", "results/adaptive_depth/static_controls.json",
        "results/adaptive_depth/pre_fit_tests.log",
        "results/gca_development/protocol.json", "results/gca_development/analysis_summary.json",
        "results/gca_development/setwise_scores.jsonl",
        "output/pdf/group_12_gca_development_results.pdf",
    ]
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT / "tests").glob("test_adaptive_depth*.py"))]
    prep = json.loads((folder / "preparation_summary.json").read_text())
    for item in prep.get("source_artifacts", []):
        p = Path(item["path"])
        names.append(str(p.relative_to(ROOT)) if p.is_absolute() else str(p))
    for name, digest in prep.get("source_sha256", {}).items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Raw score cache changed since preparation: {name}")
        names.append(name)
    sources = [{"path": name, "sha256": sha(ROOT / name)} for name in sorted(set(names))]
    data = {"schema_version": 1, "study": "ADAPTIVE_VERIFICATION_DEPTH_V1",
            "created_utc": datetime.now(timezone.utc).isoformat(), "document_date": "2026-11-23",
            "source_artifacts": sources,
            "pre_fit_tests_passed": int(match.group(1)),
            "all_development_labels_and_pointwise_scores_previously_observed": True,
            "supplement_previously_observed_and_excluded_from_selection": True,
            "frozen_before_this_controller_adaptive_fits": True,
            "untouched_confirmation": False,
            "scope": "Locally frozen retrospective development feasibility; no new VLM inference or latency measurement."}
    path.write_text(json.dumps(data, indent=2) + "\n")
    digest = sha(path)
    path.with_suffix(".sha256").write_text(digest + "  protocol.json\n")
    print(digest)


if __name__ == "__main__":
    main()
