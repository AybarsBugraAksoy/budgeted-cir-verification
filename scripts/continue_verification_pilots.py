#!/usr/bin/env python3
"""Bounded continuation of two already specified Slurm experiments.

Waits for the existing precision job, runs its CPU analysis/audit, binds the
unchanged semantic design to the actual baseline, submits semantic collection
once and runs its analysis/audit. No tuning, automatic resubmission or external
messages. This is an experiment workflow, not an AI-generated follow-up reply.
"""
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/"results/verification_continuation"
PYTHON=ROOT/".venv311/bin/python"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def persist(path,value):
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2)+"\n")
    temporary.replace(path)


def scheduler_state(job_id):
    if not re.fullmatch(r"\d+",str(job_id)):
        raise ValueError("A numeric existing Slurm job is required")
    result=subprocess.run(["sacct","-n","-X","-j",str(job_id),"--format=State,ExitCode","--parsable2"],
                          cwd=ROOT,text=True,capture_output=True,check=True,timeout=30)
    values=[line.split("|") for line in result.stdout.splitlines() if line.strip()]
    if len(values)!=1:
        raise ValueError(f"Expected one allocation accounting row for {job_id}: {result.stdout!r}")
    return values[0][0].split()[0].rstrip("+"),values[0][1]


def run_step(state,path,key,command):
    if state["completed_steps"].get(key):
        return
    if sha(__file__)!=state["continuation_source_sha256"]:
        raise ValueError("Continuation source changed while waiting")
    state.update(stage=key,last_updated_utc=now()); persist(path,state)
    output=FOLDER/(key+".log")
    with output.open("a") as stream:
        stream.write(f"\nStarted {now()}\n"); stream.flush()
        subprocess.run([str(x) for x in command],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    state["completed_steps"][key]={"completed_utc":now(),"log_sha256":sha(output)}
    persist(path,state)


def wait_job(state,path,job_id,stage,deadline,poll):
    terminal={"COMPLETED","FAILED","CANCELLED","TIMEOUT","OUT_OF_MEMORY","NODE_FAIL","BOOT_FAIL","DEADLINE","PREEMPTED","REVOKED"}
    while True:
        try:
            status,exit_code=scheduler_state(job_id)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError,ValueError) as error:
            state.update(stage="WAITING_SCHEDULER_METADATA",last_updated_utc=now(),scheduler_job_id=str(job_id),
                         last_scheduler_error=str(error),scheduler_metadata_retry_count=state.get("scheduler_metadata_retry_count",0)+1)
            persist(path,state)
            if time.time()>deadline:
                raise TimeoutError("Continuation deadline reached while scheduler metadata remained unavailable") from error
            time.sleep(poll)
            continue
        state.update(stage=stage,last_updated_utc=now(),scheduler_job_id=str(job_id),scheduler_state=status,scheduler_exit_code=exit_code)
        persist(path,state)
        if status in terminal:
            if status!="COMPLETED" or exit_code!="0:0":
                raise RuntimeError(f"Job {job_id} ended {status}/{exit_code}; no automatic resubmission")
            return
        if time.time()>deadline:
            raise TimeoutError("Bounded continuation deadline reached; existing Slurm job was not cancelled")
        time.sleep(poll)


def execute(args):
    FOLDER.mkdir(exist_ok=True)
    state_path=FOLDER/"state.json"
    with (FOLDER/"continuation.lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        design_path=ROOT/"results/change_keep_pilot/design_freeze.json"
        if not design_path.exists():
            raise ValueError("Semantic design must be closed before a continuation starts")
        if state_path.exists():
            if not args.resume:
                raise ValueError("Continuation state exists; explicit --resume required")
            state=read(state_path)
            if state["precision_job_id"]!=args.precision_job or state["continuation_source_sha256"]!=sha(__file__):
                raise ValueError("Existing continuation identity/source differs")
        else:
            state={"status":"ACTIVE","started_utc":now(),"last_updated_utc":now(),"stage":"initial_validation",
                "precision_job_id":args.precision_job,"semantic_job_id":None,"completed_steps":{},
                "design_freeze_sha256":sha(design_path),"continuation_source_sha256":sha(__file__),
                "deadline_epoch":time.time()+args.max_hours*3600,
                "no_retuning_or_auto_resubmission":True,"automatic_messages_sent":False}
        state.update(pid=os.getpid(),status="ACTIVE"); persist(state_path,state)
        try:
            run_step(state,state_path,"verify_closed_design",[PYTHON,"scripts/freeze_change_keep_pilot.py","--design-only"])
            wait_job(state,state_path,args.precision_job,"WAITING_PRECISION",state["deadline_epoch"],args.poll_seconds)
            run_step(state,state_path,"analyze_precision",[PYTHON,"scripts/analyze_precision_probe.py"])
            run_step(state,state_path,"audit_precision",[PYTHON,"scripts/audit_precision_probe.py"])
            run_step(state,state_path,"close_semantic_baseline",[PYTHON,"scripts/freeze_change_keep_pilot.py","--close-baseline"])
            run_step(state,state_path,"freeze_semantic_collection",[PYTHON,"scripts/freeze_change_keep_pilot.py"])
            protocol=ROOT/"results/change_keep_pilot/protocol.json"
            digest=sha(protocol)
            manifest=read(ROOT/"results/change_keep_pilot/manifest.json")
            for shard in manifest["shards"]:
                run_step(state,state_path,f"semantic_preflight_{shard['shard_id']}",[
                    PYTHON,"scripts/run_change_keep_pilot.py","--inputs",shard["inputs_path"],
                    "--manifest",shard["manifest_path"],"--protocol",protocol,"--protocol-sha256",digest,
                    "--output",shard["cache_path"],"--model-path","/leonardo_scratch/large/userexternal/aaksoy00/ee586/models/qwen2.5-vl-7b","--validate-only"])
            if not state["semantic_job_id"]:
                if state.get("semantic_submission_intent"):
                    raise RuntimeError("An earlier submission response was interrupted; resolve its job ID explicitly rather than resubmitting")
                name="ee586_ck_"+state["design_freeze_sha256"][:10]
                state["semantic_submission_intent"]={"job_name":name,"created_utc":now(),"protocol_sha256":digest}
                persist(state_path,state)
                result=subprocess.run(["sbatch","--parsable","--job-name="+name,"scripts/slurm/change_keep_pilot.sbatch",digest],
                                      cwd=ROOT,text=True,capture_output=True,check=True,timeout=120)
                job=result.stdout.strip().split(";")[0]
                if not re.fullmatch(r"\d+",job):
                    raise ValueError("Unrecognized successful semantic submission response: "+result.stdout)
                state["semantic_job_id"]=job; persist(state_path,state)
            wait_job(state,state_path,state["semantic_job_id"],"WAITING_SEMANTIC",state["deadline_epoch"],args.poll_seconds)
            run_step(state,state_path,"analyze_semantic",[PYTHON,"scripts/analyze_change_keep_pilot.py"])
            run_step(state,state_path,"audit_semantic",[PYTHON,"scripts/audit_change_keep_pilot.py"])
            run_step(state,state_path,"build_followup_report",[PYTHON,"scripts/build_verification_followup_report.py"])
            state.update(status="COMPLETE",stage="COMPLETE",completed_utc=now(),last_updated_utc=now())
            persist(state_path,state)
        except Exception as error:
            state.update(status="STOPPED",last_updated_utc=now(),error_type=type(error).__name__,error=str(error))
            persist(state_path,state)
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--precision-job",required=True)
    p.add_argument("--poll-seconds",type=int,default=60)
    p.add_argument("--max-hours",type=int,default=120)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if not 1<=args.poll_seconds<=60 or not 1<=args.max_hours<=168:
        raise ValueError("Polling must be1–60seconds; bounded duration1–168hours")
    def stopped(signum,frame):
        raise RuntimeError(f"Continuation stopped by signal {signum}; existing Slurm allocations were not cancelled")
    signal.signal(signal.SIGTERM,stopped)
    signal.signal(signal.SIGINT,stopped)
    execute(args)


if __name__=="__main__":
    main()
