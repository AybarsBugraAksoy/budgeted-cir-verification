#!/usr/bin/env python3
"""Independent reconstruction of source preparation and semantic pilot results.

This implementation imports no primary program, collector, scorer or analyzer
module. It verifies structure and provenance, not semantic entailment or human
certification. Source-only mode never reports completed neural observations.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import struct

ROOT=Path(__file__).resolve().parents[1]
CHANNELS=("change","keep","joint_forward","joint_reverse")
COUNTS={"change":580,"keep":320,"joint_forward":580,"joint_reverse":320}
POLICIES=("original20","original40","original50","change_keep_min","joint_single","joint_mean_matched","joint_min_matched","historical_two_view40")
MODEL="Qwen/Qwen2.5-VL-7B-Instruct"
REVISION="cc594898137f460bfe9f0759e9844b3ce807cfb5"
ANSWER={"True":2514,"False":4049}
PACKAGES={"torch":"2.5.1+cu121","transformers":"4.57.3","Pillow":"13.0.0"}
PROJECTION={"query_id","component_id","reference_signature","reference_image_path","instruction"}
TOL=1e-12


class AuditError(ValueError):
    pass


def require(value,message):
    if not value:
        raise AuditError(message)


def finite(value,name="number"):
    require(not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value),"Invalid "+name)
    return float(value)


def close(actual,expected,name="number",tol=1e-10):
    require(abs(finite(actual,name)-finite(expected,name))<=tol,f"{name} differs: {actual} versus {expected}")


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def unique_object(pairs):
    result={}
    for key,value in pairs:
        require(key not in result,"Duplicate JSON key: "+key)
        result[key]=value
    return result


def decode(value):
    return json.loads(value,object_pairs_hook=unique_object,
                      parse_constant=lambda value:(_ for _ in ()).throw(AuditError("Nonfinite JSON "+value)))


def read(path):
    return decode(Path(path).read_text())


def rows(path):
    return [decode(line) for line in Path(path).read_text().splitlines() if line.strip()]


def resolve(path,root=ROOT):
    path=Path(path)
    return (path if path.is_absolute() else root/path).resolve()


def indexed(values,key):
    result={}
    for value in values:
        require(value[key] not in result,"Duplicate "+key)
        result[value[key]]=value
    return result


def verify_artifacts(artifacts,root=ROOT):
    seen=set()
    for artifact in artifacts:
        path=resolve(artifact["path"],root)
        require(path not in seen and sha(path)==artifact["sha256"],"Duplicate or changed source: "+str(path))
        seen.add(path)
    return seen


def compare(actual,expected,name="result"):
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and set(actual)==set(expected),name+" field set differs")
        for key,value in expected.items():
            compare(actual[key],value,name+"."+key)
    elif isinstance(expected,list):
        require(isinstance(actual,list) and len(actual)==len(expected),name+" list length differs")
        for i,(a,b) in enumerate(zip(actual,expected)):
            compare(a,b,f"{name}[{i}]")
    elif isinstance(expected,bool) or expected is None or isinstance(expected,str):
        require(type(actual) is type(expected) and actual==expected,name+" value differs")
    else:
        close(actual,expected,name)


def mean(values):
    require(bool(values),"Cannot average an empty subgroup")
    return math.fsum(values)/len(values)


def sigmoid(value):
    value=finite(value,"binary margin")
    return 1/(1+math.exp(-value)) if value>=0 else math.exp(value)/(1+math.exp(value))


def binary_evidence(result,semantic=True):
    true=finite(result["true_logit"]); false=finite(result["false_logit"])
    close(result["score"],sigmoid(true-false),"binary support",TOL)
    require(0<=result["score"]<=1,"Binary support outside [0,1]")
    if "margin" in result:
        close(result["margin"],true-false,"raw margin",TOL)
    if not semantic:
        return float(result["score"])
    require(result["label_token_ids"]==ANSWER and result["full_vocab_dtype"]=="torch.bfloat16"
            and result["tf32_disabled"] is True and isinstance(result["bf16_reduced_precision_reduction"],bool),
            "Semantic answer token/profile changed")
    require(all(struct.unpack("<I",struct.pack("<f",value))[0]&65535==0 for value in (true,false)),
            "Recorded original-head logits do not lie on the BF16 grid")
    normalizer=finite(result["full_vocab_logsumexp"])
    for label,value in (("true",true),("false",false)):
        close(result[label+"_logprob"],value-normalizer,"full-vocabulary label log probability",2e-5)
    mass=finite(result["label_mass"])
    require(0<=mass<=1+1e-5,"Invalid answer mass")
    close(mass,math.exp(result["true_logprob"])+math.exp(result["false_logprob"]),"answer mass",1e-6)
    greedy=result["global_greedy_token_id"]; size=result["full_vocab_size"]
    require(isinstance(size,int) and not isinstance(size,bool) and size>4049
            and isinstance(greedy,int) and not isinstance(greedy,bool) and 0<=greedy<size,"Invalid vocabulary identity")
    require(result["global_greedy_is_allowed"] is (greedy in ANSWER.values()),"Greedy allowed flag differs")
    best=finite(result["global_greedy_logit"])
    require(best>=max(true,false)-1e-6,"Greedy logit below an actual answer row")
    if greedy in ANSWER.values():
        close(best,true if greedy==2514 else false,"Allowed greedy answer logit",1e-6)
    return float(result["score"])


def validate_source_program(program,raw,projection,projection_sha,reference_sha):
    require(set(projection)==PROJECTION,"Source-program projection must not contain candidates, labels or scores")
    require(set(program)=={"schema_version","query_id","component_id","source","requested_changes","required_keeps",
                           "unresolved","status","fallback_reason","authoring","review"},"Unexpected program fields")
    require(program["schema_version"]=="change_keep_program_v1" and program["query_id"]==projection["query_id"]
            and program["component_id"]==projection["component_id"],"Source-program identity differs")
    source=program["source"]
    require(set(source)=={"instruction","instruction_sha256","reference_signature","reference_image_path","reference_image_sha256",
                         "projection_path","projection_sha256"},"Unexpected program-source fields")
    for field in ("instruction","reference_signature","reference_image_path"):
        require(source[field]==projection[field],"Source program changed original "+field)
    require(source["instruction_sha256"]==hashlib.sha256(projection["instruction"].encode()).hexdigest()
            and source["projection_sha256"]==projection_sha and source["reference_image_sha256"]==reference_sha,
            "Source instruction/projection/reference bytes differ")
    identifiers=[]
    for group in ("requested_changes","required_keeps"):
        require(isinstance(program[group],list),"Requirements must remain explicit lists")
        for entry in program[group]:
            require(set(entry)=={"id","predicate","support_kind","instruction_span","span_start","span_end","reference_observation"},
                    "Unexpected predicate fields")
            a,b=entry["span_start"],entry["span_end"]
            require(not isinstance(a,bool) and not isinstance(b,bool) and isinstance(a,int) and isinstance(b,int)
                    and 0<=a<b<=len(source["instruction"]) and source["instruction"][a:b]==entry["instruction_span"],
                    "Predicate instruction support is not an exact source span")
            require(entry["support_kind"]=="explicit_instruction" and isinstance(entry["predicate"],str)
                    and entry["predicate"].strip(),"Unsupported hard predicate")
            identifiers.append(entry["id"])
    require(len(identifiers)==len(set(identifiers)),"Repeated predicate identity")
    blocks=any(issue["blocks_execution"] for issue in program["unresolved"])
    ready=program["status"]=="ready"
    require(program["status"] in ("ready","fallback_original20"),"Unknown program status")
    require((ready and not blocks and bool(program["requested_changes"]) and not program["fallback_reason"])
            or (not ready and bool(program["fallback_reason"].strip())),"Invalid ready/fallback disposition")
    author=program["authoring"]; review=program["review"]
    require(author["method"]=="AI-authored from source-only projection and reference image"
            and author["independent_human_certification"] is False and author["new_neural_planning_calls"]==0
            and author["planning_latency_measured"] is False and review["independent_human_review"] is False,
            "Program provenance must not claim automatic measured or human-certified planning")
    require(review["raw_program_sha256"]==canonical(raw) and bool(review["notes"])
            and review["status"]==("accepted_ai_source_only" if ready else "fallback_ai_source_only"),"Source-only review/raw provenance differs")


def audit_prepared(directory,root=ROOT,check_images=True):
    directory=Path(directory); manifest=read(directory/"manifest.json")
    queries=rows(directory/"queries.jsonl"); query_by=indexed(queries,"query_id")
    programs=indexed(rows(directory/"programs_reviewed.jsonl"),"query_id")
    raw=indexed(rows(directory/"programs_raw.jsonl"),"query_id")
    precision=root/"results/precision_probe"
    projection_path=precision/"query_projection.jsonl"
    projection=indexed(rows(projection_path),"query_id")
    base=indexed(rows(precision/"queries.jsonl"),"query_id")
    verify_artifacts(read(precision/"manifest.json")["source_artifacts"],root)
    historical=indexed(rows(root/"results/development_full/model_scores.jsonl"),"query_id")
    images=read(directory/"all_images.json"); precision_images=read(precision/"all_images.json")
    require(len(queries)==36 and set(query_by)==set(programs)==set(raw)==set(base)==set(projection),"Program/prepared population differs")
    groups=Counter(q["component_id"] for q in queries)
    require(len(groups)==6 and set(groups.values())=={6},"Six complete six-wording components required")
    expected=[]; ready=0; keeps=0; fallback=[]
    for qid,q in sorted(query_by.items()):
        p=programs[qid]; original=base[qid]
        validate_source_program(p,raw[qid],projection[qid],sha(projection_path),precision_images[q["reference_image_path"]]["sha256"])
        require(q["program_sha256"]==canonical(p) and q["program_status"]==p["status"]
                and q["has_keep_channel"] is (p["status"]=="ready" and bool(p["required_keeps"]))
                and q["fallback_reason"]==p["fallback_reason"],"Prepared program disposition differs")
        for field in ("query_id","component_id","intent_id","reference_signature","reference_image_path","instruction","positives","negatives"):
            require(q[field]==original[field],"Prepared source/labels changed: "+field)
        require(q["candidate_ids"]==original["candidate_ids"][:20]
                and q["candidate_images"]=={cid:original["candidate_images"][cid] for cid in q["candidate_ids"]},"Fixed20 candidate prefix differs")
        require(historical[qid]["candidate_ids"]==q["candidate_ids"],"Historical two-view pool differs")
        compare(q["historical_two_view40_scores"],[(s[0]+s[1])/2 for s in historical[qid]["scores"]],"historical two-view means")
        channels=CHANNELS if q["has_keep_channel"] else ("change","joint_forward")
        if p["status"]!="ready":
            fallback.append(qid); channels=()
        else:
            ready+=1; keeps+=bool(p["required_keeps"])
        for rank,candidate in enumerate(q["candidate_ids"],1):
            for channel in channels:
                expected.append({"context_id":f"{qid}:{rank:02d}:{channel}","query_id":qid,"component_id":q["component_id"],
                    "intent_id":q["intent_id"],"reference_signature":q["reference_signature"],"instruction":q["instruction"],
                    "reference":q["reference_image_path"],"candidate":q["candidate_images"][candidate],"candidate_id":candidate,
                    "retrieval_rank":rank,"channel":channel,"program_sha256":canonical(p)})
    expected.sort(key=lambda r:r["context_id"])
    require(ready==29 and keeps==16 and len(fallback)==7,"Source readiness counts differ")
    compare(rows(directory/"inputs.jsonl"),expected,"central semantic inference inputs")
    require(Counter(r["channel"] for r in expected)==COUNTS,"Actual channel allocation differs")
    expected_images={r[f] for r in expected for f in ("reference","candidate")}|{p["source"]["reference_image_path"] for p in programs.values()}
    require(set(images)==expected_images,"Actual source-image scope differs")
    for path,pin in images.items():
        require(pin==precision_images[path],"Semantic image proof differs from frozen gallery proof")
        if check_images:
            require(Path(path).stat().st_size==pin["bytes"] and sha(path)==pin["sha256"],"Actual image bytes changed")
    ordered=sorted(expected,key=lambda r:(hashlib.sha256(("change-keep-pilot-context-v1:"+r["context_id"]).encode()).hexdigest(),r["context_id"]))
    for i,shard in enumerate(manifest["shards"]):
        assigned=sorted(ordered[i::4],key=lambda r:r["context_id"])
        require(shard["shard_id"]==i and len(assigned)==450,"Physical shard size/identity differs")
        compare(rows(resolve(shard["inputs_path"],root)),assigned,"physical shard inputs")
        require(shard["context_ids"]==[r["context_id"] for r in assigned],"Physical shard context identities differ")
        descriptor=read(resolve(shard["manifest_path"],root))
        require(descriptor["role"]=="change-keep-pilot-shard" and descriptor["context_ids"]==shard["context_ids"],"Shard descriptor differs")
        verify_artifacts(descriptor["source_artifacts"],root)
    require(manifest["query_ids"]==sorted(query_by) and manifest["channel_counts"]==COUNTS
            and manifest["fallback_query_ids"]==fallback and manifest["expected_judgments"]==1800,"Central manifest differs")
    verify_artifacts(manifest["source_artifacts"],root)
    return manifest,queries,programs,expected,images


def rank_and_measure(ids,support,positive,negative):
    require(len(ids)==len(support) and len(set(ids))==len(ids),"Candidate identities repeat or disagree with supports")
    scores=[finite(value,"candidate support") for value in support]
    require(all(0<=s<=1 for s in scores),"Candidate support outside [0,1]")
    ranking=[ids[i] for i in sorted(range(len(ids)),key=lambda i:(-scores[i],i))]
    positive=set(positive); negative=set(negative)
    require(positive and not positive&negative,"Public positives/explicit negatives invalid")
    hits=0; values=[]
    for rank,candidate in enumerate(ranking[:10],1):
        if candidate in positive:
            hits+=1; values.append(hits/rank)
    return ranking,{"ap10":math.fsum(values)/min(10,len(positive)),
                    "explicit_negative_rate10":sum(c in negative for c in ranking[:10])/10,
                    "unjudged_rate10":sum(c not in positive|negative for c in ranking[:10])/10}


def independent_gate(summaries):
    main=summaries["change_keep_min"]; base=summaries["original20"]
    return {"mean_AP_at_least_original20_plus_one_pp":main["mean_ap10"]+TOL>=base["mean_ap10"]+.01,
            "mean_AP_strictly_above_matched_joint_mean":main["mean_ap10"]>summaries["joint_mean_matched"]["mean_ap10"]+TOL,
            "mean_AP_strictly_above_joint_single":main["mean_ap10"]>summaries["joint_single"]["mean_ap10"]+TOL,
            "mean_AP_strictly_above_matched_joint_min":main["mean_ap10"]>summaries["joint_min_matched"]["mean_ap10"]+TOL,
            "observed_worst_wording_AP_at_least_original20":main["worst_wording_ap10"]+TOL>=base["worst_wording_ap10"],
            "explicit_negative_exposure_at_most_original20":main["explicit_negative_rate10"]<=base["explicit_negative_rate10"]+TOL}


def reconstruct_policies(queries,contexts,observations,baseline):
    require(len(queries)==36 and len(contexts)==len(observations)==len(baseline)==1800,"Incomplete actual semantic or baseline collection")
    intended=indexed(contexts,"context_id"); observed=indexed(observations,"context_id")
    require(set(observed)==set(intended),"Actual semantic context set differs")
    support={}; diagnostics=[]
    for identity,source in sorted(intended.items()):
        row=observed[identity]
        require(all(row[k]==v for k,v in source.items()) and row["input_fingerprint"]==canonical(source),"Source context/fingerprint differs")
        value=binary_evidence(row["result"])
        require(row["result"]["channel"]==source["channel"] and row["result"]["program_sha256"]==source["program_sha256"],"Actual channel/program evidence differs")
        support[source["query_id"],source["retrieval_rank"],source["channel"]]=value
        diagnostics.append({"context_id":identity,"query_id":source["query_id"],"component_id":source["component_id"],
                            "channel":source["channel"],"candidate_id":source["candidate_id"],"retrieval_rank":source["retrieval_rank"],
                            "score":value,"label_mass":row["result"]["label_mass"],"global_greedy_is_allowed":row["result"]["global_greedy_is_allowed"]})
    baseline_by={}
    for row in baseline:
        identity=row["query_id"],row["retrieval_rank"]
        require(identity not in baseline_by,"Duplicate actual baseline judgment")
        binary_evidence(row["result"]["readouts"]["full_bf16"],semantic=False)
        baseline_by[identity]=row
    per_query=[]; by_policy=defaultdict(list); baseline_order_diff=0
    for q in sorted(queries,key=lambda r:r["query_id"]):
        qid=q["query_id"]; ids=q["candidate_ids"]
        base=[baseline_by[qid,i] for i in range(1,51)]
        require([r["candidate_id"] for r in base[:20]]==ids,"Fresh baseline candidate prefix differs")
        for row in base:
            require(all(row[k]==q[k] for k in ("query_id","component_id","intent_id","reference_signature","instruction"))
                    and row["reference"]==q["reference_image_path"],"Fresh baseline metadata differs")
        base_ids=[r["candidate_id"] for r in base]
        base_scores=[r["result"]["readouts"]["full_bf16"]["score"] for r in base]
        base_margin=[r["result"]["readouts"]["full_bf16"]["margin"] for r in base]
        choices={f"original{k}":(base_ids[:k],base_scores[:k],k) for k in (20,40,50)}
        for depth in (20,40,50):
            a=sorted(range(depth),key=lambda i:(-base_scores[i],i)); b=sorted(range(depth),key=lambda i:(-base_margin[i],i))
            baseline_order_diff+=a!=b
        fallback=q["program_status"]!="ready"
        if fallback:
            require(not any(key[0]==qid for key in support),"Fallback input acquired new semantic judgments")
            for policy in ("change_keep_min","joint_single","joint_mean_matched","joint_min_matched"):
                choices[policy]=(ids,base_scores[:20],20)
        else:
            change=[support[qid,r,"change"] for r in range(1,21)]
            joint=[support[qid,r,"joint_forward"] for r in range(1,21)]
            keep=[support[qid,r,"keep"] for r in range(1,21)] if q["has_keep_channel"] else [1.]*20
            reverse=[support[qid,r,"joint_reverse"] for r in range(1,21)] if q["has_keep_channel"] else joint
            cost=40 if q["has_keep_channel"] else 20
            choices.update(change_keep_min=(ids,[min(a,b) for a,b in zip(change,keep)],cost),
                           joint_single=(ids,joint,20),joint_mean_matched=(ids,[(a+b)/2 for a,b in zip(joint,reverse)],cost),
                           joint_min_matched=(ids,[min(a,b) for a,b in zip(joint,reverse)],cost))
        choices["historical_two_view40"]=(ids,q["historical_two_view40_scores"],40)
        for policy in POLICIES:
            candidate_ids,values,cost=choices[policy]
            ranking,metric=rank_and_measure(candidate_ids,values,q["positives"],q["negatives"])
            record={"query_id":qid,"component_id":q["component_id"],"policy":policy,"ranking":ranking,**metric,
                    "logical_judgments":cost,"fallback_original20":fallback and policy in ("change_keep_min","joint_single","joint_mean_matched","joint_min_matched"),
                    "program_status":q["program_status"],"has_keep_channel":q["has_keep_channel"]}
            per_query.append(record); by_policy[policy].append(record)
    summaries={}; components=[]
    for policy in POLICIES:
        values=by_policy[policy]; grouped=defaultdict(list)
        for row in values:grouped[row["component_id"]].append(row)
        for group,local in sorted(grouped.items()):
            require(len(local)==6,"A reference component lost one native wording")
            components.append({"component_id":group,"policy":policy,"mean_ap10":mean([r["ap10"] for r in local]),
                "worst_wording_ap10":min(r["ap10"] for r in local),"explicit_negative_rate10":mean([r["explicit_negative_rate10"] for r in local]),
                "unjudged_rate10":mean([r["unjudged_rate10"] for r in local]),"logical_judgments":sum(r["logical_judgments"] for r in local)})
        cost=sum(r["logical_judgments"] for r in values)
        summaries[policy]={"mean_ap10":mean([r["ap10"] for r in values]),
                           "worst_wording_ap10":mean([min(r["ap10"] for r in local) for local in grouped.values()]),
                           "explicit_negative_rate10":mean([r["explicit_negative_rate10"] for r in values]),
                           "unjudged_rate10":mean([r["unjudged_rate10"] for r in values]),
                           "logical_judgments":cost,"mean_logical_judgments":cost/36,"logical_image_presentations":2*cost}
    contrasts={}; main=by_policy["change_keep_min"]
    for policy in POLICIES:
        if policy=="change_keep_min":continue
        other=by_policy[policy]
        contrasts["change_keep_min_minus_"+policy]={
            k:summaries["change_keep_min"][k]-summaries[policy][k]
            for k in ("mean_ap10","worst_wording_ap10","explicit_negative_rate10","unjudged_rate10")}
        contrasts["change_keep_min_minus_"+policy].update(
            helped_query_count=sum(a["ap10"]>b["ap10"]+TOL for a,b in zip(main,other)),
            harmed_query_count=sum(a["ap10"]<b["ap10"]-TOL for a,b in zip(main,other)),
            same_AP_query_count=sum(abs(a["ap10"]-b["ap10"])<=TOL for a,b in zip(main,other)),
            top10_ranking_changed_query_count=sum(a["ranking"][:10]!=b["ranking"][:10] for a,b in zip(main,other)))
    subsets={}
    for name,predicate in (("ready_with_keep",lambda q:q["program_status"]=="ready" and q["has_keep_channel"]),
                           ("ready_without_keep",lambda q:q["program_status"]=="ready" and not q["has_keep_channel"]),
                           ("fallback_original20",lambda q:q["program_status"]!="ready")):
        wanted={q["query_id"] for q in queries if predicate(q)}
        subsets[name]={"query_count":len(wanted),"policies":{policy:{
            "mean_ap10":mean([r["ap10"] for r in by_policy[policy] if r["query_id"] in wanted]),
            "explicit_negative_rate10":mean([r["explicit_negative_rate10"] for r in by_policy[policy] if r["query_id"] in wanted]),
            "logical_judgments":sum(r["logical_judgments"] for r in by_policy[policy] if r["query_id"] in wanted)} for policy in POLICIES},
            "worst_wording_claim":False}
    require(summaries["change_keep_min"]["logical_judgments"]==summaries["joint_mean_matched"]["logical_judgments"]==1040
            and summaries["joint_single"]["logical_judgments"]==720,"Logical policy budgets differ")
    gate=independent_gate(summaries)
    result={"query_count":36,"component_count":6,"ready_query_count":29,"ready_with_keep_query_count":16,"fallback_query_count":7,
            "summaries":summaries,"contrasts":contrasts,"eligibility_conditions":gate,
            "eligible_for_larger_semantic_study":all(gate.values()),"pilot_eligibility_is_superiority_or_efficiency_confirmation":False,
            "subset_diagnostics":subsets,"baseline_probability_vs_margin_ranking_difference_count":baseline_order_diff,
            "cost_accounting":{"new_physical_semantic_forwards":1800,"new_semantic_image_presentations":3600,
                "main_new_channel_judgments":900,"joint_control_new_judgments":900,"reused_fallback_judgments":140,
                "main_logical_judgments":1040,"matched_joint_logical_judgments":1040,"matched_joint_min_logical_judgments":1040,"joint_single_logical_judgments":720,
                "neural_planning_calls":0,"planning_latency_measured":False,"per_policy_deployment_latency_measured":False}}
    return result,per_query,components,diagnostics


def verify_protocol(path,digest=None,root=ROOT):
    path=Path(path); expected=digest or path.with_suffix(".sha256").read_text().split()[0]
    require(sha(path)==expected==path.with_suffix(".sha256").read_text().split()[0],"Semantic protocol hash/sidecar differs")
    protocol=read(path); bound=verify_artifacts(protocol["source_artifacts"],root)
    require(Path(__file__).resolve() in bound,"The semantic protocol must bind this independent auditor")
    return protocol,bound,expected


def verify_baseline(directory,manifest,bound,root=ROOT):
    path=directory/"baseline_closure.json"; closure=read(path)
    require(set(closure)=={"status","precision_protocol_sha256","readout","query_ids","expected_judgments",
                           "precision_analysis","precision_independent_audit","cache_paths","source_artifacts"},"Baseline closure schema changed")
    descriptor=read(directory/"baseline_descriptor.json"); precision=root/"results/precision_probe"
    require(closure["status"]=="PASS" and closure["readout"]=="full_bf16" and closure["query_ids"]==manifest["query_ids"]
            and closure["expected_judgments"]==1800 and len(closure["cache_paths"])==4
            and {resolve(p,root) for p in closure["cache_paths"]}=={resolve(p,root) for p in descriptor["cache_paths"]},
            "Baseline role, population or exact raw cache set changed")
    actual_protocol=precision/"protocol.json"
    require(closure["precision_protocol_sha256"]==sha(actual_protocol)==actual_protocol.with_suffix(".sha256").read_text().split()[0],
            "Actual precision baseline protocol changed")
    pinned=verify_artifacts(closure["source_artifacts"],root)
    required={path.resolve(),actual_protocol.resolve(),*(resolve(p,root) for p in closure["cache_paths"])}
    summaries={}
    for role,name in (("precision_analysis","analysis_summary.json"),("precision_independent_audit","independent_audit.json")):
        artifact=closure[role]; actual=resolve(artifact["path"],root)
        require(actual==(precision/name).resolve() and sha(actual)==artifact["sha256"],"Baseline audit/analysis path or hash changed")
        required.add(actual); require(actual in pinned,"Actual baseline result omitted from closure")
        summaries[role]=read(actual)
    require(required<=bound and (required-{path.resolve()})<=pinned,"Semantic protocol or baseline closure omits actual baseline proof")
    analysis=summaries["precision_analysis"]; audit=summaries["precision_independent_audit"]
    require(analysis["status"]==audit["status"]=="PASS" and audit["analysis_sha256"]==sha(precision/"analysis_summary.json")
            and analysis["protocol_sha256"]==audit["protocol_sha256"]==closure["precision_protocol_sha256"],"Baseline result/audit is absent or stale")
    require(audit["queries"]==36 and audit["new_physical_forward_evaluations"]==1800,"Audited baseline population differs")
    for flag in ("actual_final_states_and_checkpoint_rows_verified","selected_FP32_dot_products_independently_checked",
                 "all_rankings_quality_metrics_and_gate_reconstructed"):
        require(audit[flag] is True,"Actual precision baseline audit is incomplete")
    for artifact in analysis["source_artifacts"]:
        require(resolve(artifact["path"],root) in pinned,"Baseline closure omits analyzed raw source")
    baseline=[]
    for cache in closure["cache_paths"]:
        baseline.extend(rows(resolve(cache,root)))
    require(len(baseline)==1800 and {r["query_id"] for r in baseline}==set(manifest["query_ids"]),"Actual baseline judgments incomplete")
    return baseline,closure


def utc(value):
    date=datetime.fromisoformat(value)
    require(date.tzinfo is not None,"Process timestamp must be timezone-aware")
    return date


def independent_prompt(context,program,prompt):
    """Render this fixed two-image Qwen template independently of the scorer."""
    groups={"change":["requested_changes"],"keep":["required_keeps"],
            "joint_forward":["requested_changes","required_keeps"],
            "joint_reverse":["required_keeps","requested_changes"]}
    channel=context["channel"]; definition=prompt["channels"][channel]
    require(definition["clause_order"]==groups[channel],"Changed channel predicate order")
    blocks=[]
    for group in groups[channel]:
        if not program[group]:continue
        title="REQUESTED CHANGES:" if group=="requested_changes" else "REQUIRED RETAINED PROPERTIES:"
        lines=[title]
        for i,requirement in enumerate(program[group],1):
            lines.append(f"{i}. Predicate ({requirement['id']}): {requirement['predicate']}")
            lines.append("   Supporting instruction span: "+requirement["instruction_span"])
            if requirement["reference_observation"]:
                lines.append("   Explanatory reference observation (not an additional requirement): "+requirement["reference_observation"])
        blocks.append("\n".join(lines))
    text=definition["user_template"].format(instruction=context["instruction"],clauses="\n\n".join(blocks))
    image="<|vision_start|><|image_pad|><|vision_end|>"
    return ("<|im_start|>system\n"+definition["system_prompt"]+"<|im_end|>\n<|im_start|>user\n"
            +"Reference image:"+image+"Candidate image:"+image+text+"<|im_end|>\n<|im_start|>assistant\n")


def process_ledger(events,run,shard_id,runtime):
    processes={}; active=None; last_time=None
    for event in events:
        require(event["run_fingerprint"]==run and event["shard_id"]==shard_id,"Process identity differs")
        timestamp=utc(event["utc"])
        require(last_time is None or timestamp>=last_time,"Actual process events overlap or run backwards in time")
        last_time=timestamp; pid=event["process_id"]; kind=event["event"]
        if kind=="start":
            require(active is None and pid not in processes,"Overlapping/duplicate collection process")
            processes[pid]={"start":event}; active=pid
        elif kind=="model_loaded":
            require(active==pid and "loaded" not in processes[pid],"Unexpected model-loaded event")
            actual_runtime=event["runtime"]
            require({k:v for k,v in actual_runtime.items() if k!="model_load_seconds"}=={k:v for k,v in runtime.items() if k!="model_load_seconds"},
                    "Resumed model runtime profile changed")
            processes[pid]["loaded"]=event
        elif kind in ("complete","failed"):
            require(active==pid and "terminal" not in processes[pid],"Unexpected or duplicate terminal event")
            processes[pid]["terminal"]=event; active=None
        else:
            raise AuditError("Unknown process event")
    require(active is None and processes and all("terminal" in p for p in processes.values()),"Unclosed actual process ledger")
    return processes


def inspect_shard(shard,directory,protocol_sha,closure,root=ROOT):
    cache=resolve(shard["cache_path"],root)
    paths={key:Path(str(cache)+suffix) for key,suffix in (("cache",""),("journal",".judgments.jsonl"),
            ("batches",".batches.jsonl"),("provenance",".provenance.json"),("summary",".summary.json"),("processes",".processes.jsonl"))}
    actual=rows(cache); intended=rows(resolve(shard["inputs_path"],root))
    require(len(actual)==len(intended)==450 and actual==rows(paths["journal"]),"Actual cache differs from complete durable journal")
    require(rows(paths["batches"])==[r["batch_stats"] for r in actual],"Batch ledger does not match actual observations")
    central=read(directory/"manifest.json"); pins=read(directory/"all_images.json")
    prompt_path=root/"prompts/change_keep_v1.json"; prompt=read(prompt_path)
    programs=indexed(rows(resolve(central["programs_path"],root)),"query_id")
    integrity_path=resolve(central.get("model_integrity_path","results/precision_probe/model_integrity.json"),root)
    integrity=read(integrity_path)
    wanted=sorted({r[key] for r in intended for key in ("reference","candidate")})
    expected={"model_id":MODEL,"model_revision":REVISION,"model_path":str(resolve(integrity["model_path"],root)),
            "dtype":"bfloat16","attention_implementation":"sdpa","seed":586,"min_pixels":200704,"max_pixels":401408,
            "batch_size":1,"max_input_tokens":8192,"scoring_head":"original_full_vocabulary_bfloat16","channel_names":list(CHANNELS),
            "protocol_sha256":protocol_sha,"manifest_sha256":sha(resolve(shard["manifest_path"],root)),
            "inputs_sha256":sha(resolve(shard["inputs_path"],root)),"programs_sha256":sha(resolve(central["programs_path"],root)),
            "prompt_sha256":sha(prompt_path),"model_integrity_sha256":sha(integrity_path),
            "collector_sha256":sha(root/"scripts/run_change_keep_pilot.py"),"baseline_closure_sha256":sha(directory/"baseline_closure.json"),
            "precision_protocol_sha256":closure["precision_protocol_sha256"],"scorer_sha256":sha(root/"src/change_keep_verifier.py"),
            "program_validator_sha256":sha(root/"src/change_keep_program.py"),"frozen_loader_sha256":sha(root/"scripts/run_local_verifier.py"),
            "packages":PACKAGES,"prompt":prompt,"shard_id":shard["shard_id"],"images":{p:pins[p] for p in wanted},
            "expected_judgments":450,"program_generation_neural_calls":0,"planning_latency_measured":False}
    provenance=read(paths["provenance"]); run=canonical(expected)
    compare(provenance["configuration"],expected,"Actual model/prompt/program/run configuration")
    require(provenance["run_fingerprint"]==run,"Run fingerprint differs from exact canonical UTF8 configuration")
    runtime=provenance["runtime"]
    require(runtime["torch"]==PACKAGES["torch"] and runtime["transformers"]==PACKAGES["transformers"]
            and runtime["tf32_allowed"] is False and isinstance(runtime["bf16_reduced_precision_reduction"],bool),"Actual runtime package/precision profile differs")
    events=rows(paths["processes"])
    processes=process_ledger(events,run,shard["shard_id"],runtime)
    counts=Counter()
    for index,(record,source) in enumerate(zip(actual,intended)):
        require(set(record)==set(source)|{"run_fingerprint","input_fingerprint","result","batch_stats"}
                and all(record[k]==v for k,v in source.items()) and record["input_fingerprint"]==canonical(source)
                and record["run_fingerprint"]==run,"Actual source/run/journal record changed")
        result=record["result"]; binary_evidence(result)
        require(result["program_sha256"]==source["program_sha256"] and result["channel"]==source["channel"]
                and re.fullmatch("[0-9a-f]{64}",result["rendered_prompt_sha256"]),"Missing actual channel/program/prompt identity")
        require(result["rendered_prompt_sha256"]==hashlib.sha256(independent_prompt(source,programs[source["query_id"]],prompt).encode()).hexdigest(),
                "Actual rendered prompt differs from independent source-program/channel reconstruction")
        require(result["bf16_reduced_precision_reduction"]==runtime["bf16_reduced_precision_reduction"],"Reduction mode changed during collection")
        require(isinstance(result["input_tokens"],int) and not isinstance(result["input_tokens"],bool) and 0<result["input_tokens"]<=8192,"Actual token budget violated")
        grids=result["image_grid_thw"]
        require(isinstance(grids,list) and len(grids)==2 and all(isinstance(g,list) and len(g)==3 and all(isinstance(v,int) and not isinstance(v,bool) and v>0 for v in g) for g in grids),
                "Every actual context requires two positive image grids")
        stats=record["batch_stats"]; pid=stats["process_id"]
        require(pid in processes and "loaded" in processes[pid] and stats["batch_offset"]==index
                and stats["batch_size"]==stats["upstream_forward_count"]==1,"Observation lacks one loaded process and actual forward")
        counts[pid]+=1
        for key in ("preprocessing_seconds","gpu_forward_and_readout_seconds","total_scorer_wall_seconds"):
            require(finite(stats[key],key)>=0,"Negative actual runtime")
    completed=0
    for pid,process in processes.items():
        start=process["start"]; terminal=process["terminal"]
        require(start["already_complete"]==completed and start["pending"]==450-completed,"Resume count differs from actual prefix")
        completed+=counts[pid]
        if terminal["event"]=="complete":
            require(terminal["new_upstream_forwards"]==counts[pid],"Actual process count differs")
    require(completed==450,"Actual process ledger does not account for all successful contexts")
    failure_path=Path(str(cache)+".failures.jsonl")
    if failure_path.exists():
        paths["failures"]=failure_path
        failures=rows(failure_path)
        require(not any(f["phase"]=="semantic_collection" for f in failures),
                "Semantic failure attempts may include extra neural forwards; explicit physical-cost amendment required")
    summary=read(paths["summary"])
    require(summary["event"]=="complete" and summary["successful_contexts"]==summary["expected"]==450
            and summary["actual_new_upstream_forwards"]==450 and summary["actual_new_image_presentations"]==900
            and summary["run_fingerprint"]==run,"Completed semantic summary differs")
    final=list(processes.values())[-1]["terminal"]
    close(summary["wall_seconds"],final["wall_seconds"],"Last physical-process wall time")
    measured={"shard_id":shard["shard_id"],"actual_new_upstream_forwards":450,"actual_new_image_presentations":900,
        "physical_process_count":len(processes),"failed_process_count":sum(p["terminal"]["event"]=="failed" for p in processes.values()),
        "sum_preprocessing_seconds":math.fsum(r["batch_stats"]["preprocessing_seconds"] for r in actual),
        "sum_gpu_forward_and_readout_seconds":math.fsum(r["batch_stats"]["gpu_forward_and_readout_seconds"] for r in actual),
        "maximum_input_tokens":max(r["result"]["input_tokens"] for r in actual),
        "full_vocab_allowed_greedy_count":sum(r["result"]["global_greedy_is_allowed"] for r in actual),
        "mean_full_vocab_answer_mass":mean([r["result"]["label_mass"] for r in actual]),
        "last_process_wall_seconds":summary["wall_seconds"],"runtime":runtime}
    return actual,run,[{"path":str(p),"sha256":sha(p)} for p in paths.values()],measured


def audit(directory,protocol_path,digest=None,root=ROOT):
    _,bound,protocol_sha=verify_protocol(protocol_path,digest,root)
    manifest,queries,programs,contexts,_=audit_prepared(directory,root)
    baseline,closure=verify_baseline(directory,manifest,bound,root)
    records=[]; runs=[]; sources=[]; runtime=[]
    for shard in manifest["shards"]:
        observed,run,artifacts,measured=inspect_shard(shard,directory,protocol_sha,closure,root)
        records.extend(observed); runs.append(run); sources.extend(artifacts); runtime.append(measured)
    require(len(set(runs))==4,"Physical shard run fingerprints repeat")
    scientific,rankings,components,channels=reconstruct_policies(queries,contexts,records,baseline)
    summary_path=directory/"analysis_summary.json"; summary=read(summary_path)
    for key,value in scientific.items():
        compare(summary[key],value,"Analysis "+key)
    compare(rows(directory/"policy_rankings.jsonl"),rankings,"All eight policy rankings and per-input metrics")
    compare(rows(directory/"component_metrics.jsonl"),components,"All component metrics")
    compare(rows(directory/"channel_diagnostics.jsonl"),channels,"All actual channel diagnostics")
    compare(summary["runtime_observations"],runtime,"Actual runtime observations")
    require(summary["status"]=="PASS" and summary["protocol_sha256"]==protocol_sha
            and summary["baseline_closure_sha256"]==sha(directory/"baseline_closure.json")
            and summary["precision_protocol_sha256"]==closure["precision_protocol_sha256"]
            and summary["new_quality_improvement_established"] is False,"Analysis result scope/provenance changed")
    verify_artifacts(summary["source_artifacts"],root)
    require({resolve(a["path"],root) for a in sources}<={resolve(a["path"],root) for a in summary["source_artifacts"]},"Analysis omits an actual raw source")
    verify_protocol(protocol_path,protocol_sha,root)
    return {"status":"PASS","protocol_sha256":protocol_sha,"analysis_sha256":sha(summary_path),
            "baseline_closure_sha256":sha(directory/"baseline_closure.json"),"queries":36,"reference_components":6,
            "actual_semantic_forwards":1800,"policies":8,"gate_conditions":6,
            "source_programs_inputs_and_projection_verified":True,"actual_baseline_closure_verified":True,
            "all_actual_run_prompt_program_model_fingerprints_verified":True,"all_eight_rankings_metrics_and_gate_reconstructed":True,
            "all_actual_journals_batches_process_ledgers_verified":True,"no_unaccounted_semantic_failure_attempts":True,
            "eligible_for_larger_semantic_study":scientific["eligible_for_larger_semantic_study"],
            "superiority_or_efficiency_confirmation":False,"independent_human_semantic_certification":False,
            "independent_implementation":"Standard-library reconstruction; imports no primary program, scorer, collector or analyzer",
            "source_artifacts":sources,"scope":"Six observed development components; local reconstruction, not fresh confirmation."}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=ROOT/"results/change_keep_pilot")
    parser.add_argument("--protocol",type=Path,default=ROOT/"results/change_keep_pilot/protocol.json")
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--source-only",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args(argv); directory=args.directory.resolve()
    destination=args.output or directory/("source_audit.json" if args.source_only else "independent_audit.json")
    try:
        if args.source_only:
            _,queries,_,contexts,_=audit_prepared(directory)
            result={"status":"PASS","scope":"Prepared source-program/input integrity only; no completed neural or baseline audit claimed",
                    "queries":len(queries),"contexts_planned":len(contexts),"baseline_outputs_read":False,"neural_inference_performed":False}
        else:
            result=audit(directory,args.protocol,args.protocol_sha256)
    except (AuditError,KeyError,ValueError,TypeError,OSError) as error:
        result={"status":"FAIL","error_type":type(error).__name__,"error":str(error)}
        destination.write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2)); raise SystemExit(1)
    destination.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="source_artifacts"},indent=2))


if __name__=="__main__":
    main()
