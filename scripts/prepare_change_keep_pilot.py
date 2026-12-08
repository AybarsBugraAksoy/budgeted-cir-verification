#!/usr/bin/env python3
"""Stage fixed-pool semantic channels without reading fresh baseline scores."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"scripts"))
from change_keep_program import canonical_sha256, validate_program
from prepare_precision_probe import read_rows, sha, write_exact, unique_rows

CHANNELS=("change","keep","joint_forward","joint_reverse")
SHARD_SALT="change-keep-pilot-context-v1"
EXPECTED_CHANNEL_COUNTS={"change":580,"keep":320,"joint_forward":580,"joint_reverse":320}


def require(condition,message):
    if not condition:
        raise ValueError(message)


def channels_for(program):
    if program["status"]!="ready":
        return ()
    return ("change","keep","joint_forward","joint_reverse") if program["required_keeps"] else ("change","joint_forward")


def context_shards(contexts):
    identities=[row["context_id"] for row in contexts]
    require(len(identities)==1800 and len(set(identities))==1800,"Need exactly1800 distinct semantic contexts")
    ordered=sorted(contexts,key=lambda row:(hashlib.sha256(f"{SHARD_SALT}:{row['context_id']}".encode()).hexdigest(),row["context_id"]))
    return [sorted(ordered[i::4],key=lambda row:row["context_id"]) for i in range(4)]


def make_contexts(queries,programs):
    contexts=[]
    for query in queries:
        program=programs[query["query_id"]]
        require(query["program_sha256"]==canonical_sha256(program),"Reviewed program identity changed")
        for rank,cid in enumerate(query["candidate_ids"],1):
            for channel in channels_for(program):
                contexts.append({"context_id":f"{query['query_id']}:{rank:02d}:{channel}",
                    "query_id":query["query_id"],"component_id":query["component_id"],"intent_id":query["intent_id"],
                    "reference_signature":query["reference_signature"],"instruction":query["instruction"],
                    "reference":query["reference_image_path"],"candidate":query["candidate_images"][cid],
                    "candidate_id":cid,"retrieval_rank":rank,"channel":channel,"program_sha256":query["program_sha256"]})
    return sorted(contexts,key=lambda row:row["context_id"])


def prepare(output):
    output=Path(output).resolve(); precision=ROOT/"results/precision_probe"
    paths=[precision/"queries.jsonl",precision/"manifest.json",precision/"all_images.json",precision/"query_projection.jsonl",
           output/"programs_raw.jsonl",output/"programs_reviewed.jsonl",output/"program_preparation_summary.json",
           ROOT/"results/development_full/model_scores.jsonl",ROOT/"src/change_keep_program.py",Path(__file__).resolve()]
    sources={str(path):sha(path) for path in paths}
    base=unique_rows(read_rows(paths[0])); projection=unique_rows(read_rows(paths[3]))
    raw=unique_rows(read_rows(paths[4])); programs=unique_rows(read_rows(paths[5])); historical=unique_rows(read_rows(paths[7]))
    require(len(base)==36 and set(base)==set(projection)==set(raw)==set(programs),"Semantic source/prepared query sets differ")
    pins=json.loads(paths[2].read_text()); precision_manifest=json.loads(paths[1].read_text())
    queries=[]; ready=0; keep_count=0; fallback=[]
    for qid,source in sorted(base.items()):
        program=programs[qid]
        validate_program(program,projection[qid],reference_image_sha256=pins[source["reference_image_path"]]["sha256"],
                         raw_program=raw[qid],require_review=True)
        require(source["instruction"]==program["source"]["instruction"] and source["component_id"]==program["component_id"],
                "Program and original input metadata differ")
        require(historical[qid]["candidate_ids"]==source["candidate_ids"][:20],"Historical two-view pool differs from fixed20")
        old=historical[qid]["scores"]
        require(len(old)==20 and all(len(values)==3 for values in old),"Incomplete historical three-wording score context")
        has_keep=program["status"]=="ready" and bool(program["required_keeps"])
        ready+=program["status"]=="ready"; keep_count+=has_keep
        if program["status"]!="ready":
            fallback.append(qid)
        queries.append({name:source[name] for name in ("query_id","component_id","intent_id","reference_signature","instruction","reference_image_path")}
                       | {"candidate_ids":source["candidate_ids"][:20],
                          "candidate_images":{cid:source["candidate_images"][cid] for cid in source["candidate_ids"][:20]},
                          "positives":source["positives"],"negatives":source["negatives"],
                          "program_sha256":canonical_sha256(program),"program_status":program["status"],
                          "has_keep_channel":has_keep,"fallback_reason":program["fallback_reason"],
                          "historical_two_view40_scores":[(values[0]+values[1])/2 for values in old],
                          "historical_two_view40_scope":"Descriptive historical cache: exact frozen two_view mean of first two wording scores, not a fresh paired precision comparison."})
    require(ready==29 and keep_count==16 and len(fallback)==7,"Source-program readiness differs from reviewed fixed pilot")
    contexts=make_contexts(queries,programs)
    require(dict(Counter(row["channel"] for row in contexts))==EXPECTED_CHANNEL_COUNTS,"Semantic channel counts differ")
    assignments=context_shards(contexts)
    wanted={row[field] for row in contexts for field in ("reference","candidate")}
    wanted|={program["source"]["reference_image_path"] for program in programs.values()}
    semantic_pins={path:pins[path] for path in sorted(wanted)}
    for path,pin in semantic_pins.items():
        require(Path(path).stat().st_size==pin["bytes"] and sha(path)==pin["sha256"],"Actual semantic source image changed")
    require(all(sha(path)==digest for path,digest in sources.items()),"Source changed during semantic preparation")
    shards=[]
    for index,rows in enumerate(assignments):
        folder=output/"shards"/f"shard_{index}"
        shards.append({"shard_id":index,"context_ids":[row["context_id"] for row in rows],
                       "query_ids":sorted({row["query_id"] for row in rows}),"query_count":len({row["query_id"] for row in rows}),
                       "expected_judgments":450,"manifest_path":str(folder/"manifest.json"),
                       "inputs_path":str(folder/"inputs.jsonl"),"cache_path":str(folder/"semantic_scores.jsonl")})
    baseline={"role":"planned fresh precision full-vocabulary BF16 baseline, not yet an observed score export",
              "directory":str(precision),"manifest_path":str(precision/"manifest.json"),
              "expected_query_ids":sorted(base),"candidate_depths":[20,40,50],
              "cache_paths":[shard["cache_path"] for shard in precision_manifest["shards"]],
              "readout":"full_bf16","baseline_closure_required_before_semantic_collection":True,
              "new_baseline_scores_read_during_preparation":False}
    manifest={"schema_version":1,"study":"change-keep-fixed20-pilot-v1","split":"development",
              "query_count":36,"component_count":6,"native_wordings_per_component":6,"candidate_count":20,
              "ready_query_count":29,"ready_with_keep_query_count":16,"fallback_query_ids":fallback,
              "fallback_query_count":7,"query_ids":sorted(base),"expected_judgments":1800,
              "channel_names":list(CHANNELS),"channel_counts":EXPECTED_CHANNEL_COUNTS,
              "programs_path":str(paths[5]),"queries_path":str(output/"queries.jsonl"),
              "inputs_path":str(output/"inputs.jsonl"),"shard_salt":SHARD_SALT,"shards":shards,
              "unique_actual_images":len(semantic_pins),"source_artifacts":[{"path":path,"sha256":digest} for path,digest in sorted(sources.items())],
              "logical_judgments":{"change_keep_min":1040,"joint_mean_matched":1040,"joint_min_matched":1040,"joint_single":720,
                                    "original20":720,"original40":1440,"original50":1800,"historical_two_view40":1440},
              "new_semantic_judgments":{"change_keep_min":900,"joint_controls":900,"combined_physical_collection":1800},
              "reused_fallback_original20_judgments":140,
              "scope":"Observed-development six-component pilot. AI-authored manually reviewed source programs, not an automatic planner or fresh confirmation."}
    write_exact(output/"queries.jsonl",queries,True); write_exact(output/"inputs.jsonl",contexts,True)
    write_exact(output/"all_images.json",semantic_pins); write_exact(output/"baseline_descriptor.json",baseline)
    write_exact(output/"manifest.json",manifest)
    shared=[{"path":str(output/name),"sha256":sha(output/name)} for name in
            ("manifest.json","inputs.jsonl","queries.jsonl","all_images.json","programs_reviewed.jsonl","baseline_descriptor.json")]
    for shard,rows in zip(shards,assignments):
        descriptor={**shard,"role":"change-keep-pilot-shard","central_directory":str(output),
                    "programs_path":str(paths[5]),"source_artifacts":shared}
        write_exact(Path(shard["manifest_path"]),descriptor); write_exact(Path(shard["inputs_path"]),rows,True)
    for name in ("logs","runtime_audit"):
        (output/name).mkdir(exist_ok=True)
    return {"status":"PASS","queries":36,"components":6,"new_contexts":1800,"channel_counts":EXPECTED_CHANNEL_COUNTS,
            "ready_queries":29,"with_keep_queries":16,"fallback_queries":7,"unique_actual_images":len(semantic_pins),
            "baseline_scores_read":False,"new_inference_performed":False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results/change_keep_pilot")
    args=parser.parse_args()
    print(json.dumps(prepare(args.output),indent=2))


if __name__=="__main__":
    main()
