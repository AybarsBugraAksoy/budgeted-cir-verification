#!/usr/bin/env python3
"""Prepare the same two DEVELOPMENT families for a separate GCA runtime probe.

Only original20 actual scores define incumbents. Challenger absolute scores and
all outcomes are excluded from routing; public labels remain analysis metadata.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from grouped_setwise_admission import GCAConfig, expected_context, make_plan


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path): return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def write_exact(path,content):
    if path.exists() and path.read_bytes()!=content:
        raise ValueError(f"Refusing incompatible overwrite: {path}")
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists(): path.write_bytes(content)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results/gca_smoke")
    args=parser.parse_args()
    expanded=ROOT/"results/breadth_development/coverage/top100_manifest.jsonl"
    score_path=ROOT/"results/development_full/model_scores.jsonl"
    records={r["query_id"]:r for r in rows(expanded)}
    scores={r["query_id"]:r for r in rows(score_path)}
    if len(records)!=216 or set(records)!=set(scores) or any(r["split"]!="development" for r in records.values()):
        raise ValueError("Require complete216-input development source only")
    families=sorted({r["intent_id"] for r in records.values()})
    if len(families)!=36: raise ValueError("Require exact36 development families")
    seed="aca-smoke-v1"
    selected=sorted(families,key=lambda s:(hashlib.sha256((seed+":"+s).encode()).hexdigest(),s))[:2]
    chosen=sorted((r for r in records.values() if r["intent_id"] in selected),key=lambda r:r["query_id"])
    if len(chosen)!=12 or any(sum(r["intent_id"]==f for r in chosen)!=6 for f in selected):
        raise ValueError("Require two complete six-wording families")
    config=GCAConfig();plans=[];inputs=[]
    for source in chosen:
        qid=source["query_id"];old=scores[qid]
        if source["candidate_ids"][:20]!=old["candidate_ids"] or len(old["scores"])!=20:
            raise ValueError("Actual original20 cached scores do not align")
        plan=make_plan(qid,source["candidate_ids"][:44],[s[0] for s in old["scores"]],config)
        metadata={k:source[k] for k in ("intent_id","reference_group","reference_signature","reference_image","instruction")}
        plans.append({**plan.to_mapping(),**metadata,"positives":source["positives"],"negatives":source["negatives"]})
        for group in plan.groups:
            for order in config.orders:
                context=expected_context(plan,group.group_id,order)
                inputs.append({**context,**metadata,"candidate_images":{cid:source["candidate_images"][cid] for cid in context["candidate_order"]}})
    sources=[{"path":str(p),"sha256":sha(p)} for p in [expanded,score_path,Path(__file__).resolve(),ROOT/"src/grouped_setwise_admission.py"]]
    selection={"role":"DEVELOPMENT_ONLY_EXECUTION_SMOKE_NOT_CONFIRMATORY_EVALUATION",
        "selection_seed":seed,"selection_rule":"First2 development intent IDs by SHA256(seed + ':' + intent_id), all6 wordings",
        "selected_intent_ids":selected,"query_ids":[r["query_id"] for r in chosen],
        "new_setwise_model_outputs_previously_observed":False,"source_artifacts":sources}
    manifest={"study":"gca-fixed-groups-v1-development-smoke","split":"development",
        "selection_seed":seed,"selected_intent_ids":selected,"query_ids":selection["query_ids"],
        "query_count":12,"family_count":2,"group_count":36,"expected_judgments":72,
        "controller_config":asdict(config),"queries":plans,"pointwise_scores_reused":240,
        "logical_ranking_prompts_per_query":26,"logical_image_presentations_per_query":100,
        "distinct_candidate_images_per_query":44,"new_setwise_image_presentations":720,
        "source_artifacts":sources,"scope":"Tiny development runtime/behavior probe only; no confirmatory population claim. No challenger absolute scores inform routing. Reversal leaves the central candidate fixed."}
    for name,value in [("selection.json",selection),("manifest.json",manifest)]:
        write_exact(args.output/name,(json.dumps(value,ensure_ascii=False,indent=2)+"\n").encode())
    write_exact(args.output/"inputs.jsonl","".join(json.dumps(x,ensure_ascii=False)+"\n" for x in inputs).encode())
    print(json.dumps({"queries":12,"groups":36,"contexts":72,"new_image_presentations":720,"selected_intent_ids":selected,"output":str(args.output)},indent=2))


if __name__=="__main__": main()
