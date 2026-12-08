#!/usr/bin/env python3
"""Collect one frozen 450-context change/keep development pilot shard."""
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
from change_keep_verifier import ChangeKeepQwen,CHANNELS,ANSWER_IDS,canonical_sha256,frozen,validate_context_program,validate_prompt,validate_result

MODEL_ID="Qwen/Qwen2.5-VL-7B-Instruct"
REVISION="cc594898137f460bfe9f0759e9844b3ce807cfb5"
PACKAGES={"torch":"2.5.1+cu121","transformers":"4.57.3","Pillow":"13.0.0"}
CONTEXT_FIELDS={"context_id","query_id","component_id","intent_id","reference_signature","instruction",
                "reference","candidate","candidate_id","retrieval_rank","channel","program_sha256"}


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(path):
    value=Path(path)
    return (value if value.is_absolute() else ROOT / value).resolve()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def companion(path,suffix):
    return Path(str(path)+suffix)


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


def validate_contexts(contexts,programs,context_ids):
    if len(contexts)!=450 or len(context_ids)!=450 or len(set(context_ids))!=450:
        raise ValueError("Each semantic worker requires exactly450 distinct frozen contexts")
    if [r.get("context_id") for r in contexts]!=context_ids or context_ids!=sorted(context_ids):
        raise ValueError("Inference contexts differ from the exact ordered shard assignment")
    identities={}
    for context in contexts:
        if set(context)!=CONTEXT_FIELDS:
            raise ValueError("Inference context fields must not contain labels, scores or undeclared fields")
        rank=context["retrieval_rank"]
        if (isinstance(rank,bool) or not isinstance(rank,int) or not 1<=rank<=20
                or context["context_id"]!=f"{context['query_id']}:{rank:02d}:{context['channel']}"):
            raise ValueError("Invalid exact context identity or candidate rank")
        if context["query_id"] not in programs:
            raise ValueError("Scoring context has no frozen source program")
        validate_context_program(context,programs[context["query_id"]])
        if (any(not isinstance(context[k],str) or not context[k] for k in CONTEXT_FIELDS if k!="retrieval_rank")
                or any(not Path(context[k]).is_absolute() for k in ("reference","candidate"))
                or context["reference"]==context["candidate"]):
            raise ValueError("Missing input text, invalid staged images or included reference candidate")
        key=context["query_id"],rank
        identity=context["candidate_id"],context["candidate"]
        if key in identities and identities[key]!=identity:
            raise ValueError("A candidate changes identity or image between semantic channels")
        identities[key]=identity


def validate_baseline_closure(path,central,bound):
    """A planned baseline descriptor alone cannot authorize model collection."""
    path=resolve(path)
    if path not in bound:
        raise ValueError("Final semantic collection protocol must bind the actual baseline closure")
    closure=read(path)
    expected_fields={"status","precision_protocol_sha256","readout","query_ids","expected_judgments",
                     "precision_analysis","precision_independent_audit","cache_paths","source_artifacts"}
    if (set(closure)!=expected_fields or closure["status"]!="PASS" or closure["readout"]!="full_bf16"
            or closure["query_ids"]!=central["query_ids"] or closure["expected_judgments"]!=1800):
        raise ValueError("Actual baseline closure is incomplete, wrong-readout or wrong-query")
    descriptor_path=path.parent / "baseline_descriptor.json"
    descriptor=read(descriptor_path)
    precision_directory=resolve(descriptor["directory"])
    precision_protocol=precision_directory / "protocol.json"
    digest=sha(precision_protocol)
    if closure["precision_protocol_sha256"]!=digest or precision_protocol.with_suffix(".sha256").read_text().split()[0]!=digest:
        raise ValueError("Actual precision baseline protocol changed after closure")
    precision_manifest=read(precision_directory / "manifest.json")
    expected_cache_paths={resolve(s["cache_path"]) for s in precision_manifest["shards"]}
    cache_paths=[resolve(p) for p in closure["cache_paths"]]
    if (len(cache_paths)!=4 or len(set(cache_paths))!=4 or set(cache_paths)!=expected_cache_paths
            or precision_manifest["query_ids"]!=central["query_ids"] or precision_manifest["expected_judgments"]!=1800):
        raise ValueError("Closed precision caches do not cover the exact semantic source population")
    artifacts={}
    for item in closure["source_artifacts"]:
        source=resolve(item["path"])
        if source in artifacts or sha(source)!=item["sha256"]:
            raise ValueError("Duplicate or changed actual baseline-closure dependency")
        artifacts[source]=item["sha256"]
    analysis_path=resolve(closure["precision_analysis"]["path"])
    audit_path=resolve(closure["precision_independent_audit"]["path"])
    required={precision_protocol,analysis_path,audit_path,*cache_paths}
    if not required<=bound or not required<=set(artifacts):
        raise ValueError("Actual precision protocol, analyses and four caches must be bound before semantic inference")
    for item in (closure["precision_analysis"],closure["precision_independent_audit"]):
        if sha(resolve(item["path"]))!=item["sha256"]:
            raise ValueError("Closed baseline analysis/audit binding changed")
    analysis=read(analysis_path); audit=read(audit_path)
    if (analysis.get("status")!="PASS" or audit.get("status")!="PASS"
            or analysis.get("protocol_sha256")!=digest or audit.get("protocol_sha256")!=digest
            or audit.get("analysis_sha256")!=sha(analysis_path)
            or audit.get("queries")!=36 or audit.get("new_physical_forward_evaluations")!=1800):
        raise ValueError("Precision baseline has not completed its matching actual analysis and independent audit")
    for flag in ("actual_final_states_and_checkpoint_rows_verified","selected_FP32_dot_products_independently_checked",
                 "all_rankings_quality_metrics_and_gate_reconstructed"):
        if audit.get(flag) is not True:
            raise ValueError("Actual baseline arithmetic audit is incomplete")
    for item in analysis["source_artifacts"]:
        source=resolve(item["path"])
        if sha(source)!=item["sha256"] or artifacts.get(source)!=item["sha256"]:
            raise ValueError("Actual baseline cache/journal/provenance changed after audited closure")
    return closure


def validate_inputs(args):
    if (args.model_id,args.revision,args.seed,args.min_pixels,args.max_pixels,args.batch_size,args.max_input_tokens)!=(
            MODEL_ID,REVISION,586,200704,401408,1,8192):
        raise ValueError("Only the frozen original pointwise model/execution settings are allowed")
    if sha(args.protocol)!=args.protocol_sha256 or args.protocol.with_suffix(".sha256").read_text().split()[0]!=args.protocol_sha256:
        raise ValueError("Semantic protocol differs from explicit frozen SHA256/sidecar")
    protocol=read(args.protocol); bound=set()
    for artifact in protocol["source_artifacts"]:
        path=resolve(artifact["path"])
        if path in bound or sha(path)!=artifact["sha256"]:
            raise ValueError(f"Changed or duplicate semantic protocol source: {path}")
        bound.add(path)
    manifest=read(args.manifest); directory=resolve(manifest["central_directory"])
    central_path=directory / "manifest.json"; central=read(central_path)
    programs_path=resolve(central["programs_path"]); image_path=directory / "all_images.json"
    integrity_path=resolve(central.get("model_integrity_path","results/precision_probe/model_integrity.json"))
    closure_path=directory / "baseline_closure.json"
    required={Path(__file__).resolve(),args.manifest.resolve(),args.inputs.resolve(),args.prompt.resolve(),central_path,
              resolve(central["inputs_path"]),programs_path,image_path,integrity_path,closure_path,directory / "baseline_descriptor.json",
              (ROOT / "src/change_keep_verifier.py").resolve(),(ROOT / "src/change_keep_program.py").resolve(),
              Path(frozen.__file__).resolve()}
    if not required<=bound:
        raise ValueError("Protocol omits collector/scorer/program/prompt/input/image/model proof dependencies")
    baseline=validate_baseline_closure(closure_path,central,bound)
    if (manifest.get("role")!="change-keep-pilot-shard" or central["expected_judgments"]!=1800
            or central["query_count"]!=36 or central["component_count"]!=6
            or central["channel_counts"]!={"change":580,"keep":320,"joint_forward":580,"joint_reverse":320}
            or tuple(central["channel_names"])!=CHANNELS or manifest["expected_judgments"]!=450):
        raise ValueError("Semantic pilot population, channel allocation or physical cost changed")
    shard=next((s for s in central["shards"] if s["shard_id"]==manifest["shard_id"]),None)
    if (shard is None or args.output.resolve()!=resolve(shard["cache_path"])
            or args.inputs.resolve()!=resolve(shard["inputs_path"])):
        raise ValueError("Semantic input/output paths differ from the frozen physical shard")
    programs_list=rows(programs_path); programs={r["query_id"]:r for r in programs_list}
    if len(programs)!=36 or len(programs_list)!=36:
        raise ValueError("Require all36 source programs, including seven explicit fallbacks")
    contexts=rows(args.inputs); validate_contexts(contexts,programs,manifest["context_ids"])
    central_contexts=rows(resolve(central["inputs_path"]))
    central_index={r["context_id"]:r for r in central_contexts}
    if len(central_contexts)!=1800 or len(central_index)!=1800 or any(central_index.get(r["context_id"])!=r for r in contexts):
        raise ValueError("Shard contexts are not exact members of the frozen central inference table")
    prompt=read(args.prompt); validate_prompt(prompt)
    all_images=read(image_path); images={}
    for name in sorted({r[k] for r in contexts for k in ("reference","candidate")}):
        path=Path(name); pin=all_images[name]
        if path.stat().st_size!=pin["bytes"] or sha(path)!=pin["sha256"]:
            raise ValueError(f"Actual semantic image bytes changed: {path}")
        with Image.open(path) as image:
            if list(image.size)!=pin["dimensions"]:
                raise ValueError("Actual semantic image dimensions changed")
            image.verify()
        images[name]=pin
    for qid in {r["query_id"] for r in contexts}:
        program=programs[qid]
        if program["source"]["reference_image_sha256"]!=images[program["source"]["reference_image_path"]]["sha256"]:
            raise ValueError("A program's reference bytes differ from the actual paired image")
    integrity=read(integrity_path)
    if (integrity["status"]!="PASS" or integrity["model"]!=MODEL_ID or integrity["revision"]!=REVISION
            or resolve(integrity["model_path"])!=args.model_path.resolve() or integrity["file_count"]!=14):
        raise ValueError("Missing pinned checkpoint byte-verification proof")
    for item in integrity["files"]:
        path=args.model_path / item["file"]
        if path.stat().st_size!=item["bytes"] or (not item["file"].endswith(".safetensors") and sha(path)!=item["sha256"]):
            raise ValueError("Actual checkpoint/tokenizer configuration changed")
    return manifest,central,contexts,programs,prompt,images,integrity_path,baseline


def check_record(record,context,run):
    if set(record)!=set(context)|{"run_fingerprint","input_fingerprint","result","batch_stats"}:
        raise ValueError("Missing or undeclared semantic journal fields")
    if any(record.get(k)!=v for k,v in context.items()) or record.get("run_fingerprint")!=run or record.get("input_fingerprint")!=frozen.fingerprint(context):
        raise ValueError("Semantic observation differs from its frozen input/run fingerprint")
    result=record["result"]; validate_result(result)
    if (result["label_token_ids"]!=ANSWER_IDS or result.get("channel")!=context["channel"]
            or result.get("program_sha256")!=context["program_sha256"]
            or len(result.get("rendered_prompt_sha256",""))!=64):
        raise ValueError("Semantic model evidence has changed label rows, channel, source program or prompt proof")
    stats=record["batch_stats"]
    if stats.get("upstream_forward_count")!=1 or stats.get("batch_size")!=1:
        raise ValueError("One actual semantic context requires exactly one original model forward")
    for field in ("preprocessing_seconds","gpu_forward_and_readout_seconds","total_scorer_wall_seconds"):
        value=stats.get(field)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError(f"Missing or invalid actual measured runtime: {field}")


def load_journal(path,contexts,run):
    observed=rows(path) if path.exists() else []
    if len(observed)>len(contexts):
        raise ValueError("Journal has observations outside the frozen semantic shard")
    for record,context in zip(observed,contexts):
        check_record(record,context,run)
    return observed


def execute(args):
    manifest,central,contexts,programs,prompt,images,integrity_path,baseline=validate_inputs(args)
    if args.validate_only:
        print(json.dumps({"status":"PASS","shard_id":manifest["shard_id"],"planned_new_forwards":450,
                          "fallback_model_calls":0,"unique_actual_images":len(images),"neural_inference_performed":False},indent=2))
        return 0
    packages={name:importlib.metadata.version(name) for name in PACKAGES}
    if packages!=PACKAGES:
        raise ValueError("Semantic runtime differs from the original frozen pointwise package profile")
    config={"model_id":MODEL_ID,"model_revision":REVISION,"model_path":str(args.model_path.resolve()),
            "dtype":"bfloat16","attention_implementation":"sdpa","seed":586,
            "min_pixels":200704,"max_pixels":401408,"batch_size":1,"max_input_tokens":8192,
            "scoring_head":"original_full_vocabulary_bfloat16","channel_names":list(CHANNELS),
            "protocol_sha256":args.protocol_sha256,"manifest_sha256":sha(args.manifest),"inputs_sha256":sha(args.inputs),
            "programs_sha256":sha(resolve(central["programs_path"])),"prompt_sha256":sha(args.prompt),
            "model_integrity_sha256":sha(integrity_path),"collector_sha256":sha(Path(__file__)),
            "baseline_closure_sha256":sha(resolve(manifest["central_directory"]) / "baseline_closure.json"),
            "precision_protocol_sha256":baseline["precision_protocol_sha256"],
            "scorer_sha256":sha(ROOT / "src/change_keep_verifier.py"),"program_validator_sha256":sha(ROOT / "src/change_keep_program.py"),
            "frozen_loader_sha256":sha(Path(frozen.__file__)),"packages":packages,"prompt":prompt,
            "shard_id":manifest["shard_id"],"images":images,"expected_judgments":450,
            "program_generation_neural_calls":0,"planning_latency_measured":False}
    run=frozen.fingerprint(config)
    output=args.output.resolve(); output.parent.mkdir(parents=True,exist_ok=True)
    with companion(output,".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        provenance_path=companion(output,".provenance.json")
        if provenance_path.exists():
            provenance=read(provenance_path)
            if provenance.get("configuration")!=config or provenance.get("run_fingerprint")!=run or not args.resume:
                raise ValueError("Existing semantic run requires identical provenance and explicit --resume")
        else:
            if args.resume or any(companion(output,s).exists() for s in ("",".judgments.jsonl",".batches.jsonl",".processes.jsonl",".summary.json")):
                raise ValueError("Orphan/resume semantic observations have no original matching provenance")
            provenance={"configuration":config,"run_fingerprint":run,"started_utc":datetime.now(timezone.utc).isoformat(),
                        "hostname":os.uname().nodename,"slurm_job_id":os.environ.get("SLURM_JOB_ID")}
            write_json(provenance_path,provenance)
        journal_path=companion(output,".judgments.jsonl"); journal=load_journal(journal_path,contexts,run)
        frozen.atomic_jsonl(output,journal)
        if len(journal)==len(contexts):
            print(json.dumps({"event":"already_complete","new_neural_forwards":0,"successful_contexts":len(journal)}))
            return 0
        process_id=uuid.uuid4().hex
        common={"process_id":process_id,"run_fingerprint":run,"shard_id":manifest["shard_id"],
                "slurm_job_id":os.environ.get("SLURM_JOB_ID"),"hostname":os.uname().nodename,
                "cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES")}
        process_path=companion(output,".processes.jsonl"); started=time.monotonic()
        frozen.append_jsonl(process_path,{**common,"event":"start","utc":datetime.now(timezone.utc).isoformat(),
                                         "already_complete":len(journal),"pending":len(contexts)-len(journal)})
        args.rewrite_system=frozen.REWRITE_SYSTEM; model=None
        try:
            model=ChangeKeepQwen(args,prompt)
            provenance["runtime"]=model.runtime; write_json(provenance_path,provenance)
            frozen.append_jsonl(process_path,{**common,"event":"model_loaded","utc":datetime.now(timezone.utc).isoformat(),"runtime":model.runtime})
            print(json.dumps({"event":"model_loaded",**model.runtime}),flush=True)
            initial=len(journal)
            for offset,context in enumerate(contexts[initial:],initial):
                try:
                    result,stats=model.score_context(context,programs[context["query_id"]])
                    record={**context,"run_fingerprint":run,"input_fingerprint":frozen.fingerprint(context),
                            "result":result,"batch_stats":{**stats,"process_id":process_id,"batch_offset":offset}}
                    check_record(record,context,run)
                except Exception as error:
                    frozen.append_jsonl(companion(output,".failures.jsonl"),{**common,"phase":"semantic_collection",
                        "context_id":context["context_id"],"error_type":type(error).__name__,"error":str(error)})
                    raise
                frozen.append_jsonl(journal_path,record); journal.append(record)
                if len(journal)%25==0 or len(journal)==len(contexts):
                    frozen.atomic_jsonl(output,journal)
                    progress={"event":"progress","successful_contexts":len(journal),"expected":len(contexts),
                              "actual_new_image_presentations":2*len(journal),"elapsed_seconds":time.monotonic()-started}
                    write_json(companion(output,".summary.json"),progress); print(json.dumps(progress),flush=True)
        except Exception as error:
            if model is None:
                frozen.append_jsonl(companion(output,".failures.jsonl"),{**common,"phase":"model_initialization","error_type":type(error).__name__,"error":str(error)})
            frozen.append_jsonl(process_path,{**common,"event":"failed","utc":datetime.now(timezone.utc).isoformat(),
                                             "wall_seconds":time.monotonic()-started,"error_type":type(error).__name__,"error":str(error)})
            raise
        frozen.atomic_jsonl(output,journal)
        frozen.atomic_jsonl(companion(output,".batches.jsonl"),[r["batch_stats"] for r in journal])
        summary={"event":"complete","successful_contexts":len(journal),"expected":len(contexts),
                 "actual_new_upstream_forwards":len(journal),"actual_new_image_presentations":2*len(journal),
                 "new_contexts_this_process":len(contexts)-initial,"resumed":bool(initial),
                 "wall_seconds":time.monotonic()-started,"model_runtime":model.runtime,"run_fingerprint":run,
                 "scope":"Actual BF16 semantic contexts only; baseline/fallback judgments are reused separately; manual program-authoring latency is not measured."}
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
    p.add_argument("--prompt",type=Path,default=ROOT / "prompts/change_keep_v1.json")
    p.add_argument("--model-id",default=MODEL_ID); p.add_argument("--revision",default=REVISION)
    p.add_argument("--seed",type=int,default=586); p.add_argument("--min-pixels",type=int,default=200704)
    p.add_argument("--max-pixels",type=int,default=401408); p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--max-input-tokens",type=int,default=8192)
    p.add_argument("--validate-only",action="store_true"); p.add_argument("--resume",action="store_true")
    return execute(p.parse_args())


if __name__=="__main__":
    raise SystemExit(main())
