#!/usr/bin/env python3
"""Collect one frozen shard of the paired answer-head precision probe."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
from paired_precision_verifier import PairedPrecisionQwen,READOUT_NAMES,frozen,validate_payload,validate_result

MODEL_ID="Qwen/Qwen2.5-VL-7B-Instruct"
REVISION="cc594898137f460bfe9f0759e9844b3ce807cfb5"
PACKAGES={"torch":"2.5.1+cu121","transformers":"4.57.3","Pillow":"13.0.0"}


def sha(path):
    value=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            value.update(block)
    return value.hexdigest()


def resolve(path):
    value=Path(path)
    return (value if value.is_absolute() else ROOT / value).resolve()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def companion(path,suffix):
    return Path(str(path)+suffix)


def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


def validate_contexts(contexts,query_ids):
    wanted_fields={"judgment_id","query_id","component_id","intent_id","reference_signature",
                   "instruction","reference","candidate","candidate_id","retrieval_rank"}
    if len(contexts)!=450 or len(set(query_ids))!=9:
        raise ValueError("The probe shard requires nine queries and 450 actual pointwise forwards")
    if any(set(row)!=wanted_fields for row in contexts):
        raise ValueError("Inference rows must contain only the declared input fields, not labels or old scores")
    if len({r["judgment_id"] for r in contexts})!=450:
        raise ValueError("Duplicate actual judgment identity")
    expected=[]
    for qid in query_ids:
        group=[r for r in contexts if r["query_id"]==qid]
        if (len(group)!=50 or [r["retrieval_rank"] for r in group]!=list(range(1,51))
                or len({r["candidate_id"] for r in group})!=50):
            raise ValueError("Each complete query requires fifty distinct candidates in retrieval order")
        for field in ("component_id","intent_id","reference_signature","instruction","reference"):
            if len({r[field] for r in group})!=1:
                raise ValueError("A query's source metadata changed within its candidate list")
        for row in group:
            if row["judgment_id"]!=f"{qid}:{row['retrieval_rank']:02d}" or not row["instruction"].strip():
                raise ValueError("Invalid judgment ID or empty original instruction")
            if row["candidate"]==row["reference"] or any(not Path(row[f]).is_absolute() for f in ("candidate","reference")):
                raise ValueError("Reference must be excluded and image paths must be absolute")
        expected.extend(group)
    if contexts!=expected:
        raise ValueError("Shard inference rows must be a sequential prefix of complete ordered queries")


def validate_inputs(args):
    if (args.model_id,args.revision,args.seed,args.min_pixels,args.max_pixels,args.batch_size,args.max_input_tokens)!=(
            MODEL_ID,REVISION,586,200704,401408,1,8192):
        raise ValueError("Only the unchanged frozen pointwise model and execution settings are allowed")
    if sha(args.protocol)!=args.protocol_sha256:
        raise ValueError("Protocol differs from the explicitly supplied frozen SHA256")
    if args.protocol.with_suffix(".sha256").read_text().split()[0]!=args.protocol_sha256:
        raise ValueError("Protocol sidecar differs from explicitly supplied frozen SHA256")
    protocol=read(args.protocol); bound=set()
    for artifact in protocol["source_artifacts"]:
        path=resolve(artifact["path"])
        if path in bound or sha(path)!=artifact["sha256"]:
            raise ValueError(f"Changed or duplicate frozen source: {path}")
        bound.add(path)
    manifest=read(args.manifest)
    central_directory=resolve(manifest["central_directory"])
    central_path=central_directory / "manifest.json"
    central=read(central_path)
    image_path=central_directory / "all_images.json"
    integrity_path=central_directory / "model_integrity.json"
    scorer_path=ROOT / "src/paired_precision_verifier.py"
    required={args.manifest.resolve(),args.inputs.resolve(),Path(__file__).resolve(),scorer_path.resolve(),
              Path(frozen.__file__).resolve(),central_path,image_path,integrity_path}
    if not required<=bound:
        raise ValueError("Protocol does not bind collector, paired scorer, original loader or all input/image/model proofs")
    shard=next((s for s in central["shards"] if s["shard_id"]==manifest["shard_id"]),None)
    if (shard is None or args.output.resolve()!=resolve(shard["cache_path"])
            or args.inputs.resolve()!=resolve(shard["inputs_path"])):
        raise ValueError("Collector input/output paths differ from the frozen shard assignment")
    if tuple(central["readout_names"])!=READOUT_NAMES:
        raise ValueError("Paired readout set changed")
    contexts=rows(args.inputs); validate_contexts(contexts,manifest["query_ids"])
    if manifest["expected_judgments"]!=450 or central["expected_judgments"]!=1800:
        raise ValueError("Fixed paired probe size changed")
    all_images=read(image_path)
    image_pins={}
    for name in sorted({r[field] for r in contexts for field in ("reference","candidate")}):
        path=Path(name); pin=all_images[name]
        if path.stat().st_size!=pin["bytes"] or sha(path)!=pin["sha256"]:
            raise ValueError(f"Actual image bytes changed: {path}")
        with Image.open(path) as image:
            if list(image.size)!=pin["dimensions"]:
                raise ValueError("Actual image dimensions differ from the frozen proof")
            image.verify()
        image_pins[name]=pin
    integrity=read(integrity_path)
    if (integrity["status"]!="PASS" or integrity["model"]!=MODEL_ID or integrity["revision"]!=REVISION
            or resolve(integrity["model_path"])!=args.model_path.resolve() or integrity["file_count"]!=14):
        raise ValueError("Missing actual pre-inference checkpoint proof")
    for item in integrity["files"]:
        path=args.model_path / item["file"]
        if path.stat().st_size!=item["bytes"]:
            raise ValueError("Checkpoint bytes changed since central verification")
        if not item["file"].endswith(".safetensors") and sha(path)!=item["sha256"]:
            raise ValueError("Checkpoint configuration/tokenizer changed since central verification")
    return protocol,manifest,central,contexts,image_pins,integrity


def check_record(record,context,run):
    if set(record)!=set(context)|{"run_fingerprint","input_fingerprint","result","batch_stats"}:
        raise ValueError("Journal schema contains missing or undeclared evidence fields")
    if any(record.get(k)!=v for k,v in context.items()):
        raise ValueError("Journal row source differs from its exact frozen input")
    if record.get("run_fingerprint")!=run or record.get("input_fingerprint")!=frozen.fingerprint(context):
        raise ValueError("Journal run/input fingerprint changed")
    validate_result(record["result"])
    stats=record["batch_stats"]
    if stats.get("upstream_forward_count")!=1 or stats.get("readout_count")!=3:
        raise ValueError("Three readouts must come from one actual upstream forward")
    for field in ("preprocessing_seconds","instrumented_upstream_forward_seconds","two_row_bf16_seconds",
                  "two_row_fp32_seconds","paired_forward_and_evidence_seconds","total_scorer_wall_seconds"):
        if not isinstance(stats.get(field),(int,float)) or not math.isfinite(stats[field]) or stats[field]<0:
            raise ValueError(f"Missing real measured runtime field {field}")


def load_journal(path,contexts,run):
    records=rows(path) if path.exists() else []
    if len(records)>len(contexts):
        raise ValueError("Journal contains observations outside the frozen shard")
    for record,context in zip(records,contexts):
        check_record(record,context,run)
    return records


def check_saved_weights(path,journal,run):
    if not journal:
        return
    artifact=read(path)
    if (artifact.get("schema")!="precision-head-weights-v1" or artifact.get("run_fingerprint")!=run
            or artifact.get("model_id")!=MODEL_ID or artifact.get("model_revision")!=REVISION):
        raise ValueError("Selected answer-weight proof changed")
    weights=artifact["head_weights"]
    if weights.get("bias","missing") is not None:
        raise ValueError("The selected answer weights must have no bias")
    h=journal[0]["result"]["hidden_shape"][-1]
    validate_payload(weights["rows"],[2,h])
    if any(r["result"]["weight_rows_sha256"]!=weights["rows"]["sha256"]
           or r["result"]["label_token_ids"]!=weights["label_token_ids"] for r in journal):
        raise ValueError("A saved observation used different answer weights or token rows")


def execute(args):
    _,manifest,central,contexts,images,integrity=validate_inputs(args)
    if args.validate_only:
        print(json.dumps({"status":"PASS","shard_id":manifest["shard_id"],"query_count":9,
                          "planned_upstream_forwards":450,"readouts_per_forward":3,
                          "unique_actual_images":len(images),"neural_inference_performed":False},indent=2))
        return 0
    packages={name:importlib.metadata.version(name) for name in PACKAGES}
    if packages!=PACKAGES:
        raise ValueError("Runtime packages differ from the frozen original pointwise profile")
    config={"model_id":MODEL_ID,"model_revision":REVISION,"model_path":str(args.model_path.resolve()),
            "dtype":"bfloat16","attention_implementation":"sdpa","seed":586,
            "min_pixels":200704,"max_pixels":401408,"batch_size":1,"max_input_tokens":8192,
            "readout_names":list(READOUT_NAMES),"readouts_per_upstream_forward":3,
            "bf16_reduction_policy":"Observe and preserve original runtime setting; do not force a different upstream reduction mode",
            "protocol_sha256":args.protocol_sha256,"manifest_sha256":sha(args.manifest),
            "inputs_sha256":sha(args.inputs),"model_integrity_sha256":sha(resolve(manifest["central_directory"]) / "model_integrity.json"),
            "collector_sha256":sha(Path(__file__)),"scorer_sha256":sha(ROOT / "src/paired_precision_verifier.py"),
            "frozen_loader_sha256":sha(Path(frozen.__file__)),"packages":packages,
            "system_prompt":frozen.SYSTEM_PROMPT,"shard_id":manifest["shard_id"],"images":images,
            "query_count":9,"expected_judgments":450}
    run=frozen.fingerprint(config)
    output=args.output.resolve(); output.parent.mkdir(parents=True,exist_ok=True)
    with companion(output,".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        provenance_path=companion(output,".provenance.json")
        if provenance_path.exists():
            provenance=read(provenance_path)
            if provenance["configuration"]!=config or provenance["run_fingerprint"]!=run or not args.resume:
                raise ValueError("Existing collection requires identical provenance and explicit --resume")
        else:
            if args.resume or any(companion(output,suffix).exists() for suffix in (
                    "",".judgments.jsonl",".batches.jsonl",".processes.jsonl",".summary.json",".head_weights.json")):
                raise ValueError("Orphan or resume artifacts have no original matching provenance")
            provenance={"configuration":config,"run_fingerprint":run,"started_utc":datetime.now(timezone.utc).isoformat(),
                        "hostname":os.uname().nodename,"slurm_job_id":os.environ.get("SLURM_JOB_ID")}
            write_json(provenance_path,provenance)
        journal_path=companion(output,".judgments.jsonl")
        journal=load_journal(journal_path,contexts,run)
        check_saved_weights(companion(output,".head_weights.json"),journal,run)
        frozen.atomic_jsonl(output,journal)
        if len(journal)==len(contexts):
            print(json.dumps({"event":"already_complete","actual_upstream_forwards":len(journal),"new_inference":False}))
            return 0
        process_id=uuid.uuid4().hex
        common={"process_id":process_id,"run_fingerprint":run,"shard_id":manifest["shard_id"],
                "slurm_job_id":os.environ.get("SLURM_JOB_ID"),"hostname":os.uname().nodename,
                "cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES")}
        process_path=companion(output,".processes.jsonl")
        started=time.monotonic()
        frozen.append_jsonl(process_path,{**common,"event":"start","utc":datetime.now(timezone.utc).isoformat(),
                                         "already_complete":len(journal),"pending":len(contexts)-len(journal)})
        args.rewrite_system=frozen.REWRITE_SYSTEM
        model=None
        try:
            model=PairedPrecisionQwen(args)
            provenance["runtime"]=model.runtime; write_json(provenance_path,provenance)
            def publish(weights):
                validate_payload(weights["rows"],[2,weights["rows"]["shape"][1]])
                artifact={"schema":"precision-head-weights-v1","run_fingerprint":run,"model_id":MODEL_ID,
                          "model_revision":REVISION,"head_weights":weights}
                destination=companion(output,".head_weights.json")
                if destination.exists() and read(destination)!=artifact:
                    raise ValueError("Selected answer weights changed since original collection")
                if not destination.exists():
                    write_json(destination,artifact)
                provenance["head_weights_artifact_sha256"]=sha(destination)
                write_json(provenance_path,provenance)
            model.head_weights_callback=publish
            frozen.append_jsonl(process_path,{**common,"event":"model_loaded","utc":datetime.now(timezone.utc).isoformat(),"runtime":model.runtime})
            print(json.dumps({"event":"model_loaded",**model.runtime}),flush=True)
            initial=len(journal)
            for offset,context in enumerate(contexts[initial:],initial):
                try:
                    result,stats=model.score_precision(context)
                    record={**context,"run_fingerprint":run,"input_fingerprint":frozen.fingerprint(context),
                            "result":result,"batch_stats":{**stats,"process_id":process_id,"batch_offset":offset}}
                    check_record(record,context,run)
                except Exception as error:
                    frozen.append_jsonl(companion(output,".failures.jsonl"),{**common,"phase":"paired_collection",
                        "judgment_id":context["judgment_id"],"error_type":type(error).__name__,"error":str(error)})
                    raise
                frozen.append_jsonl(journal_path,record); journal.append(record)
                # Actual observations are durable first; derived cache snapshots
                # are synchronized periodically and once at normal completion.
                if len(journal)%25==0 or len(journal)==len(contexts):
                    frozen.atomic_jsonl(output,journal)
                    progress={"event":"progress","actual_upstream_forwards":len(journal),"expected":len(contexts),
                              "paired_readouts":3*len(journal),"elapsed_seconds":time.monotonic()-started}
                    write_json(companion(output,".summary.json"),progress)
                    print(json.dumps(progress),flush=True)
        except Exception as error:
            if model is None:
                frozen.append_jsonl(companion(output,".failures.jsonl"),{**common,"phase":"model_initialization",
                    "error_type":type(error).__name__,"error":str(error)})
            frozen.append_jsonl(process_path,{**common,"event":"failed","utc":datetime.now(timezone.utc).isoformat(),
                                             "wall_seconds":time.monotonic()-started,"error_type":type(error).__name__,"error":str(error)})
            raise
        frozen.atomic_jsonl(output,journal)
        frozen.atomic_jsonl(companion(output,".batches.jsonl"),[r["batch_stats"] for r in journal])
        summary={"event":"complete","actual_upstream_forwards":len(journal),"expected":len(contexts),
                 "paired_readouts":3*len(journal),"actual_image_presentations":2*len(journal),
                 "new_upstream_forwards_this_process":len(contexts)-initial,"resumed":bool(initial),
                 "wall_seconds":time.monotonic()-started,"model_runtime":model.runtime,
                 "run_fingerprint":run,"head_weights_artifact_sha256":sha(companion(output,".head_weights.json")),
                 "new_neural_judgments_counting":"One frozen-model forward per candidate; three arithmetic readouts are not three upstream judgments"}
        write_json(companion(output,".summary.json"),summary)
        frozen.append_jsonl(process_path,{**common,"event":"complete","utc":datetime.now(timezone.utc).isoformat(),
                                         "wall_seconds":summary["wall_seconds"],"new_upstream_forwards":len(contexts)-initial})
        print(json.dumps(summary,indent=2),flush=True)
        return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","manifest","protocol","output","model-path"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--protocol-sha256",required=True)
    p.add_argument("--model-id",default=MODEL_ID); p.add_argument("--revision",default=REVISION)
    p.add_argument("--seed",type=int,default=586); p.add_argument("--min-pixels",type=int,default=200704)
    p.add_argument("--max-pixels",type=int,default=401408); p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--max-input-tokens",type=int,default=8192)
    p.add_argument("--validate-only",action="store_true"); p.add_argument("--resume",action="store_true")
    return execute(p.parse_args())


if __name__=="__main__":
    raise SystemExit(main())
