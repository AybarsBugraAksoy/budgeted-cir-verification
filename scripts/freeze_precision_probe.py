#!/usr/bin/env python3
"""Bind a small paired numerical probe before new GPU readouts."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT / "results/precision_probe"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def main():
    from freeze_adaptive_depth import main as check_previous
    check_previous()
    protocol_path=FOLDER / "protocol.json"
    if protocol_path.exists():
        expected=protocol_path.with_suffix(".sha256").read_text().split()[0]
        if sha(protocol_path)!=expected:
            raise ValueError("Precision protocol changed")
        for artifact in json.loads(protocol_path.read_text())["source_artifacts"]:
            if sha(ROOT / artifact["path"])!=artifact["sha256"]:
                raise ValueError(f"Frozen precision source changed: {artifact['path']}")
        print(expected)
        return
    if list(FOLDER.glob("shards/shard_*/precision_scores.jsonl*")):
        raise ValueError("Cannot freeze after new output artifacts exist")
    integrity=json.loads((FOLDER / "model_integrity.json").read_text())
    if integrity["status"]!="PASS" or integrity["file_count"]!=14 or integrity["revision"]!="cc594898137f460bfe9f0759e9844b3ce807cfb5":
        raise ValueError("Missing actual checkpoint verification")
    log=(FOLDER / "pre_inference_tests.log").read_text()
    match=re.search(r"Ran (\d+) tests.*\n\nOK(?: \(skipped=\d+\))?\s*$",log,re.S)
    if not match or int(match.group(1))<222:
        raise ValueError("Require passing historical and new CPU integrity suite")
    torch_log=(FOLDER/"torch_cpu_tests.log").read_text()
    torch_match=re.search(r"Ran (\d+) tests.*\n\nOK\s*$",torch_log,re.S)
    if not torch_match or int(torch_match.group(1))<11:
        raise ValueError("Require nonskipped actual Torch BF16 CPU tests from GPU environment")
    names=["research/precision_probe_plan.md","results/precision_probe/analysis_plan.json",
        "src/paired_precision_verifier.py","scripts/run_precision_probe.py",
        "scripts/prepare_precision_probe.py","scripts/analyze_precision_probe.py",
        "scripts/audit_precision_probe.py","scripts/precision_probe_audit_contract.py","scripts/freeze_precision_probe.py",
        "scripts/slurm/precision_probe.sbatch","scripts/run_local_verifier.py",
        "scripts/verify_gca_model_integrity.py","results/model_pilot/model_checksums.json",
        "results/precision_probe/model_integrity.json","results/precision_probe/pre_inference_tests.log","results/precision_probe/torch_cpu_tests.log",
        "results/precision_probe/manifest.json","results/precision_probe/inputs.jsonl",
        "results/precision_probe/queries.jsonl","results/precision_probe/all_images.json",
        "results/precision_probe/query_projection.jsonl",
        "results/adaptive_depth/protocol.json","results/adaptive_depth/development_inputs.jsonl",
        "results/breadth_development/coverage/top100_manifest.jsonl"]
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT / "tests").glob("test_*precision*.py"))]
    names += [str(p.relative_to(ROOT)) for p in sorted((FOLDER / "shards").glob("shard_*/*.json*"))]
    archive=FOLDER/"pre_inference_amendment_v1"
    if archive.exists():
        names += [str(p.relative_to(ROOT)) for p in sorted(archive.rglob("*")) if p.is_file()]
    data={"schema_version":1,"study":"PAIRED_PRECISION_PROBE_V1",
        "created_utc":datetime.now(timezone.utc).isoformat(),"document_date":"2026-11-23",
        "queries":36,"components":6,"native_wordings_per_component":6,
        "candidate_depth":50,"physical_VLM_forward_evaluations":1800,"image_presentations":3600,
        "readouts":["full_bf16","two_row_bf16","two_row_fp32"],
        "source_artifacts":[{"path":n,"sha256":sha(ROOT / n)} for n in sorted(set(names))],
        "pre_inference_tests_passed":int(match.group(1)),
        "Torch_BF16_CPU_tests_passed":int(torch_match.group(1)),
        "model_revision":integrity["revision"],"model_integrity_sha256":sha(FOLDER / "model_integrity.json"),
        "all_public_labels_and_historical_pointwise_outputs_previously_observed":True,
        "new_readouts_observed_before_freeze":False,"untouched_confirmation":False}
    protocol_path.write_text(json.dumps(data,indent=2)+"\n")
    digest=sha(protocol_path)
    protocol_path.with_suffix(".sha256").write_text(digest+"  protocol.json\n")
    print(digest)


if __name__=="__main__":
    main()
