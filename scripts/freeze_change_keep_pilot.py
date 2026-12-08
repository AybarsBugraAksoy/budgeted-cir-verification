#!/usr/bin/env python3
"""Close semantic design now and bind its actual baseline before collection."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/"results/change_keep_pilot"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_once(path,value):
    data=json.dumps(value,indent=2,ensure_ascii=False)+"\n"
    if path.exists() and path.read_text()!=data:
        raise ValueError(f"Preserve existing closure: {path}")
    if not path.exists():
        path.write_text(data)


def verify(path):
    if sha(path)!=path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError(f"Closure SHA changed: {path}")
    value=read(path)
    for item in value["source_artifacts"]:
        if sha(ROOT/item["path"])!=item["sha256"]:
            raise ValueError(f"Closed source changed: {item['path']}")
    return value


def design():
    from freeze_precision_probe import main as verify_precision
    verify_precision()
    path=FOLDER/"design_freeze.json"
    if path.exists():
        verify(path); print(sha(path)); return
    if list(FOLDER.glob("shards/shard_*/semantic_scores.jsonl*")):
        raise ValueError("Cannot close a new design after semantic collection artifacts exist")
    if list((ROOT/"results/precision_probe/shards").glob("shard_*/precision_scores.jsonl*")):
        raise ValueError("This design was specified for closure before new precision outcomes")
    log=(FOLDER/"pre_inference_tests.log").read_text()
    match=re.search(r"Ran (\d+) tests.*\n\nOK(?: \(skipped=\d+\))?\s*$",log,re.S)
    torch_log=(FOLDER/"torch_cpu_tests.log").read_text()
    torch_match=re.search(r"Ran (\d+) tests.*\n\nOK\s*$",torch_log,re.S)
    if not match or int(match.group(1))<286 or not torch_match or int(torch_match.group(1))<18:
        raise ValueError("Require complete CPU suite and nonskipped Torch CPU tests")
    names=["research/change_keep_pilot_plan.md","research/change_keep_pilot_draft.md",
        "results/change_keep_pilot/analysis_plan.json","prompts/change_keep_v1.json",
        "src/change_keep_program.py","src/change_keep_verifier.py",
        "scripts/prepare_change_keep_programs.py","scripts/prepare_change_keep_pilot.py",
        "scripts/run_change_keep_pilot.py","scripts/analyze_change_keep_pilot.py",
        "scripts/audit_change_keep_pilot.py","scripts/freeze_change_keep_pilot.py",
        "scripts/continue_verification_pilots.py","scripts/build_verification_followup_report.py","tests/test_verification_continuation.py",
        "scripts/slurm/change_keep_pilot.sbatch","scripts/run_local_verifier.py",
        "results/change_keep_pilot/programs_raw.jsonl","results/change_keep_pilot/programs_reviewed.jsonl",
        "results/change_keep_pilot/program_preparation_summary.json","results/change_keep_pilot/source_program_root_review.json",
        "results/change_keep_pilot/source_audit.json",
        "results/change_keep_pilot/manifest.json","results/change_keep_pilot/inputs.jsonl",
        "results/change_keep_pilot/queries.jsonl","results/change_keep_pilot/all_images.json",
        "results/change_keep_pilot/baseline_descriptor.json","results/change_keep_pilot/pre_inference_tests.log",
        "results/change_keep_pilot/torch_cpu_tests.log","results/precision_probe/protocol.json",
        "results/precision_probe/query_projection.jsonl","results/precision_probe/model_integrity.json",
        "results/development_full/model_scores.jsonl"]
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT/"tests").glob("test_*change_keep*.py"))]
    names += [str(p.relative_to(ROOT)) for p in sorted((FOLDER/"shards").glob("shard_*/*.json*"))]
    value={"schema_version":1,"study":"CHANGE_KEEP_FIXED20_PILOT_DESIGN_V1",
        "created_utc":datetime.now(timezone.utc).isoformat(),"document_date":"2026-11-23",
        "queries":36,"components":6,"new_semantic_forwards":1800,
        "pre_inference_CPU_tests_checked":int(match.group(1)),"nonskipped_Torch_CPU_tests":int(torch_match.group(1)),
        "source_artifacts":[{"path":n,"sha256":sha(ROOT/n)} for n in sorted(set(names))],
        "design_closed_before_precision_outcomes":True,"actual_baseline_closure_pending":True,
        "human_semantic_certification":False,"untouched_confirmation":False}
    write_once(path,value); path.with_suffix(".sha256").write_text(sha(path)+"  design_freeze.json\n"); print(sha(path))


def close_baseline():
    verify(FOLDER/"design_freeze.json")
    destination=FOLDER/"baseline_closure.json"
    if destination.exists():
        record=read(destination)
        for item in record["source_artifacts"]:
            if sha(ROOT/item["path"])!=item["sha256"]:
                raise ValueError("Closed baseline changed")
        print(sha(destination)); return
    if list(FOLDER.glob("shards/shard_*/semantic_scores.jsonl*")):
        raise ValueError("Cannot close baseline after semantic collection started")
    precision=ROOT/"results/precision_probe"
    analysis_path=precision/"analysis_summary.json"; audit_path=precision/"independent_audit.json"
    analysis=read(analysis_path); audit=read(audit_path)
    if (analysis["status"]!="PASS" or audit["status"]!="PASS"
            or audit["analysis_sha256"]!=sha(analysis_path)
            or audit["protocol_sha256"]!=sha(precision/"protocol.json")
            or audit["all_rankings_quality_metrics_and_gate_reconstructed"] is not True):
        raise ValueError("Require complete independently audited precision baseline")
    manifest=read(precision/"manifest.json")
    caches=[s["cache_path"] for s in manifest["shards"]]
    names=["results/precision_probe/protocol.json","results/precision_probe/protocol.sha256",
        "results/precision_probe/manifest.json","results/precision_probe/inputs.jsonl",
        "results/precision_probe/queries.jsonl","results/precision_probe/analysis_summary.json",
        "results/precision_probe/independent_audit.json"]
    for name in caches:
        path=Path(name)
        names.append(str(path.relative_to(ROOT)))
        names += [str(p.relative_to(ROOT)) for p in sorted(path.parent.glob(path.name+".*")) if p.is_file() and not p.name.endswith(".lock")]
    query_ids=sorted(q["query_id"] for q in [json.loads(l) for l in (FOLDER/"queries.jsonl").read_text().splitlines() if l.strip()])
    record={"status":"PASS",
        "precision_protocol_sha256":sha(precision/"protocol.json"),"readout":"full_bf16",
        "query_ids":query_ids,"expected_judgments":1800,"cache_paths":caches,
        "precision_analysis":{"path":str(analysis_path),"sha256":sha(analysis_path)},
        "precision_independent_audit":{"path":str(audit_path),"sha256":sha(audit_path)},
        "source_artifacts":[{"path":n,"sha256":sha(ROOT/n)} for n in sorted(set(names))]}
    write_once(destination,record); print(sha(destination))


def final_protocol():
    design_path=FOLDER/"design_freeze.json"; value=verify(design_path)
    close_baseline()
    path=FOLDER/"protocol.json"
    if path.exists():
        verify(path); print(sha(path)); return
    baseline=read(FOLDER/"baseline_closure.json")
    names={item["path"] for item in value["source_artifacts"]}|{item["path"] for item in baseline["source_artifacts"]}
    names|={"results/change_keep_pilot/design_freeze.json","results/change_keep_pilot/design_freeze.sha256",
            "results/change_keep_pilot/baseline_closure.json"}
    protocol={"schema_version":1,"study":"CHANGE_KEEP_FIXED20_PILOT_V1",
        "created_utc":datetime.now(timezone.utc).isoformat(),"design_freeze_sha256":sha(design_path),
        "queries":36,"components":6,"candidate_count":20,"expected_judgments":1800,
        "model_id":"Qwen/Qwen2.5-VL-7B-Instruct","model_revision":"cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "source_artifacts":[{"path":n,"sha256":sha(ROOT/n)} for n in sorted(names)],
        "baseline_closure_sha256":sha(FOLDER/"baseline_closure.json"),
        "all_semantic_settings_fixed_before_precision_outputs":True,"untouched_confirmation":False}
    write_once(path,protocol); path.with_suffix(".sha256").write_text(sha(path)+"  protocol.json\n"); print(sha(path))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--design-only",action="store_true"); p.add_argument("--close-baseline",action="store_true")
    args=p.parse_args()
    if args.design_only:
        design()
    elif args.close_baseline:
        close_baseline()
    else:
        final_protocol()


if __name__=="__main__":
    main()
