#!/usr/bin/env python3
"""Analyze a fixed20 change/keep pilot without promoting a posthoc variant.

The fixed min-support method and call-matched joint mean are compared on all
36 previously observed development inputs, retaining seven original20
fallbacks. Six components support point diagnostics, not significance claims.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
CHANNELS=("change","keep","joint_forward","joint_reverse")
CHANNEL_COUNTS={"change":580,"keep":320,"joint_forward":580,"joint_reverse":320}
POLICIES=("original20","original40","original50","change_keep_min","joint_single","joint_mean_matched","joint_min_matched","historical_two_view40")
MODEL_ID="Qwen/Qwen2.5-VL-7B-Instruct"
REVISION="cc594898137f460bfe9f0759e9844b3ce807cfb5"
TOLERANCE=1e-12


def require(condition,message):
    if not condition:
        raise ValueError(message)


def sha(path):
    value=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            value.update(block)
    return value.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def mean(values):
    return math.fsum(values)/len(values)


def finite(value,name):
    require(not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value),"Invalid number: "+name)
    return float(value)


def sigmoid(margin):
    margin=finite(margin,"margin")
    if margin>=0:
        return 1/(1+math.exp(-margin))
    return math.exp(margin)/(1+math.exp(margin))


def validate_binary_result(result,semantic=True):
    true=finite(result["true_logit"],"True logit"); false=finite(result["false_logit"],"False logit")
    score=finite(result["score"],"binary support")
    require(0<=score<=1 and abs(score-sigmoid(true-false))<=TOLERANCE,"Support does not match actual binary logits")
    if "margin" in result:
        require(abs(finite(result["margin"],"margin")-(true-false))<=TOLERANCE,"Margin does not match actual logits")
    if not semantic:
        return score
    require(result["label_token_ids"]=={"True":2514,"False":4049},"Answer token identities changed")
    require(result.get("full_vocab_dtype")=="torch.bfloat16" and result.get("tf32_disabled") is True
            and isinstance(result.get("bf16_reduced_precision_reduction"),bool),"Semantic readout dtype/profile changed")
    lse=finite(result["full_vocab_logsumexp"],"full-vocabulary normalizer")
    for label,value in (("true",true),("false",false)):
        require(abs(finite(result[label+"_logprob"],label+" logprob")-(value-lse))<=2e-5,"Label log probability inconsistent")
    mass=finite(result["label_mass"],"actual answer mass")
    require(0<=mass<=1+1e-5 and abs(mass-math.exp(result["true_logprob"])-math.exp(result["false_logprob"]))<=1e-6,
            "Actual answer mass inconsistent")
    vocab=result["full_vocab_size"]; greedy=result["global_greedy_token_id"]
    require(isinstance(vocab,int) and not isinstance(vocab,bool) and vocab>4049
            and isinstance(greedy,int) and not isinstance(greedy,bool) and 0<=greedy<vocab,"Invalid vocabulary or greedy token")
    require(result["global_greedy_is_allowed"] is (greedy in (2514,4049)),"Greedy allowed-label flag differs")
    require(finite(result["global_greedy_logit"],"global greedy logit")>=max(true,false)-1e-6,"Greedy logit cannot be below answer logits")
    return score


def rank(ids,scores):
    require(len(ids)==len(scores) and len(set(ids))==len(ids),"Ranking IDs/scores differ or repeat")
    values=[finite(value,"ranking support") for value in scores]
    require(all(0<=value<=1 for value in values),"Ranking supports outside [0,1]")
    return [ids[i] for i in sorted(range(len(ids)),key=lambda i:(-values[i],i))]


def measure(ranking,positives,negatives):
    positive=set(positives); negative=set(negatives)
    require(positive and not positive&negative,"Known labels missing or overlap")
    hit=0; terms=[]
    for position,cid in enumerate(ranking[:10],1):
        if cid in positive:
            hit+=1; terms.append(hit/position)
    return {"ap10":math.fsum(terms)/min(10,len(positive)),
            "explicit_negative_rate10":sum(cid in negative for cid in ranking[:10])/10,
            "unjudged_rate10":sum(cid not in positive|negative for cid in ranking[:10])/10}


def channels_for(query):
    if query["program_status"]!="ready":
        return ()
    return CHANNELS if query["has_keep_channel"] else ("change","joint_forward")


def eligibility_conditions(summaries):
    candidate=summaries["change_keep_min"]; original=summaries["original20"]
    return {"mean_AP_at_least_original20_plus_one_pp":candidate["mean_ap10"]+TOLERANCE>=original["mean_ap10"]+.01,
            "mean_AP_strictly_above_matched_joint_mean":candidate["mean_ap10"]>summaries["joint_mean_matched"]["mean_ap10"]+TOLERANCE,
            "mean_AP_strictly_above_matched_joint_min":candidate["mean_ap10"]>summaries["joint_min_matched"]["mean_ap10"]+TOLERANCE,
            "mean_AP_strictly_above_joint_single":candidate["mean_ap10"]>summaries["joint_single"]["mean_ap10"]+TOLERANCE,
            "observed_worst_wording_AP_at_least_original20":candidate["worst_wording_ap10"]+TOLERANCE>=original["worst_wording_ap10"],
            "explicit_negative_exposure_at_most_original20":candidate["explicit_negative_rate10"]<=original["explicit_negative_rate10"]+TOLERANCE}


def analyze_records(queries,contexts,records,baseline_records):
    """Pure reconstruction used by tests; inference files are never mutated."""
    require(len(queries)==36 and len({q["query_id"] for q in queries})==36,"Need all36 distinct pilot queries")
    groups=Counter(q["component_id"] for q in queries)
    require(len(groups)==6 and set(groups.values())=={6},"Need six complete reference components")
    require(sum(q["program_status"]=="ready" for q in queries)==29
            and sum(q["has_keep_channel"] for q in queries)==16,"Program readiness/keep counts changed")
    planned={c["context_id"]:c for c in contexts}
    require(len(contexts)==len(planned)==len(records)==1800,"Need all1800 planned and collected semantic contexts")
    require(dict(Counter(c["channel"] for c in contexts))==CHANNEL_COUNTS,"Semantic channel allocations changed")
    observed={}; scores={}; diagnostics=[]
    for row in records:
        cid=row["context_id"]
        require(cid in planned and cid not in observed,"Unexpected or duplicate semantic context")
        source=planned[cid]
        require(all(row.get(k)==value for k,value in source.items()) and row["input_fingerprint"]==fingerprint(source),
                "Semantic input or source-program fingerprint changed")
        result=row["result"]; support=validate_binary_result(result)
        require(result.get("channel")==source["channel"] and result.get("program_sha256")==source["program_sha256"],
                "Semantic result uses different channel/program")
        require(row["batch_stats"].get("upstream_forward_count")==1,"Each semantic context must be one actual forward")
        observed[cid]=row; scores[source["query_id"],source["retrieval_rank"],source["channel"]]=support
        diagnostics.append({"context_id":cid,"query_id":source["query_id"],"component_id":source["component_id"],
                            "channel":source["channel"],"candidate_id":source["candidate_id"],"retrieval_rank":source["retrieval_rank"],
                            "score":support,"label_mass":result["label_mass"],
                            "global_greedy_is_allowed":result["global_greedy_is_allowed"]})
    require(set(observed)==set(planned),"Missing semantic observations")
    baseline={}
    for row in baseline_records:
        identity=(row["query_id"],row["retrieval_rank"])
        require(identity not in baseline,"Duplicate fresh baseline observation")
        result=row["result"]
        require(set(result["readouts"])=={"full_bf16","two_row_bf16","two_row_fp32"},"Fresh baseline readout contract changed")
        validate_binary_result(result["readouts"]["full_bf16"],semantic=False)
        baseline[identity]=row
    require(len(baseline)==1800,"Fresh baseline requires all1800 paired precision observations")
    per_query=[]; policy_entries=defaultdict(list); baseline_order_diff=0
    for query in sorted(queries,key=lambda q:q["query_id"]):
        qid=query["query_id"]; ids=query["candidate_ids"]
        require(len(ids)==20 and len(set(ids))==20,"Semantic candidate pool must contain20 distinct IDs")
        base=[baseline[qid,r] for r in range(1,51)]
        require([r["candidate_id"] for r in base[:20]]==ids,"Fresh baseline and semantic candidate prefix differ")
        for r in base:
            require(all(r[k]==query[k] for k in ("query_id","component_id","intent_id","reference_signature","instruction"))
                    and r["reference"]==query["reference_image_path"],"Fresh baseline source metadata differs")
        baseline_scores=[r["result"]["readouts"]["full_bf16"]["score"] for r in base]
        base_ids=[r["candidate_id"] for r in base]
        baseline_margins=[r["result"]["readouts"]["full_bf16"]["margin"] for r in base]
        values={}; logical={}
        for depth in (20,40,50):
            name=f"original{depth}"
            values[name]=(base_ids[:depth],baseline_scores[:depth]); logical[name]=depth
            baseline_order_diff+=rank(base_ids[:depth],baseline_scores[:depth])!=[base_ids[i] for i in sorted(range(depth),key=lambda i:(-baseline_margins[i],i))]
        fallback=query["program_status"]!="ready"
        if fallback:
            require(not any(key[0]==qid for key in scores),"Fallback query must not collect semantic calls")
            for name in ("change_keep_min","joint_single","joint_mean_matched","joint_min_matched"):
                values[name]=(ids,baseline_scores[:20]); logical[name]=20
        else:
            require(all(planned[f"{qid}:{r:02d}:{channel}"]["program_sha256"]==query["program_sha256"]
                        for r in range(1,21) for channel in channels_for(query)),"Expected program channels are incomplete")
            change=[scores[qid,r,"change"] for r in range(1,21)]
            joint=[scores[qid,r,"joint_forward"] for r in range(1,21)]
            keep=[scores[qid,r,"keep"] for r in range(1,21)] if query["has_keep_channel"] else [1.]*20
            reverse=[scores[qid,r,"joint_reverse"] for r in range(1,21)] if query["has_keep_channel"] else None
            values["change_keep_min"]=(ids,[min(a,b) for a,b in zip(change,keep)])
            values["joint_single"]=(ids,joint)
            values["joint_mean_matched"]=(ids,[(a+b)/2 for a,b in zip(joint,reverse)] if reverse is not None else joint)
            values["joint_min_matched"]=(ids,[min(a,b) for a,b in zip(joint,reverse)] if reverse is not None else joint)
            logical["change_keep_min"]=logical["joint_mean_matched"]=logical["joint_min_matched"]=40 if query["has_keep_channel"] else 20
            logical["joint_single"]=20
        values["historical_two_view40"]=(ids,query["historical_two_view40_scores"]); logical["historical_two_view40"]=40
        for policy in POLICIES:
            candidates,supports=values[policy]; ranking=rank(candidates,supports)
            entry={"query_id":qid,"component_id":query["component_id"],"policy":policy,"ranking":ranking,
                   **measure(ranking,query["positives"],query["negatives"]),"logical_judgments":logical[policy],
                   "fallback_original20":fallback and policy in ("change_keep_min","joint_single","joint_mean_matched","joint_min_matched"),
                   "program_status":query["program_status"],"has_keep_channel":query["has_keep_channel"]}
            per_query.append(entry); policy_entries[policy].append(entry)
    summaries={}; components=[]
    for policy in POLICIES:
        grouped=defaultdict(list); entries=policy_entries[policy]
        for entry in entries:
            grouped[entry["component_id"]].append(entry)
        minima=[]
        for component,local in sorted(grouped.items()):
            require(len(local)==6,"Component lost a native wording")
            minimum=min(v["ap10"] for v in local); minima.append(minimum)
            components.append({"component_id":component,"policy":policy,"mean_ap10":mean([r["ap10"] for r in local]),
                               "worst_wording_ap10":minimum,"explicit_negative_rate10":mean([r["explicit_negative_rate10"] for r in local]),
                               "unjudged_rate10":mean([r["unjudged_rate10"] for r in local]),
                               "logical_judgments":sum(r["logical_judgments"] for r in local)})
        summaries[policy]={"mean_ap10":mean([r["ap10"] for r in entries]),"worst_wording_ap10":mean(minima),
                           "explicit_negative_rate10":mean([r["explicit_negative_rate10"] for r in entries]),
                           "unjudged_rate10":mean([r["unjudged_rate10"] for r in entries]),
                           "logical_judgments":sum(r["logical_judgments"] for r in entries),
                           "mean_logical_judgments":mean([r["logical_judgments"] for r in entries]),
                           "logical_image_presentations":2*sum(r["logical_judgments"] for r in entries)}
    contrasts={}; main=policy_entries["change_keep_min"]
    for policy in POLICIES:
        if policy=="change_keep_min":
            continue
        control=policy_entries[policy]
        contrasts[f"change_keep_min_minus_{policy}"]={
            metric:summaries["change_keep_min"][metric]-summaries[policy][metric]
            for metric in ("mean_ap10","worst_wording_ap10","explicit_negative_rate10","unjudged_rate10")}
        contrasts[f"change_keep_min_minus_{policy}"].update(
            helped_query_count=sum(a["ap10"]>b["ap10"]+TOLERANCE for a,b in zip(main,control)),
            harmed_query_count=sum(a["ap10"]<b["ap10"]-TOLERANCE for a,b in zip(main,control)),
            same_AP_query_count=sum(abs(a["ap10"]-b["ap10"])<=TOLERANCE for a,b in zip(main,control)),
            top10_ranking_changed_query_count=sum(a["ranking"][:10]!=b["ranking"][:10] for a,b in zip(main,control)))
    gate=eligibility_conditions(summaries)
    subsets={}
    for name,predicate in (("ready_with_keep",lambda q:q["program_status"]=="ready" and q["has_keep_channel"]),
                           ("ready_without_keep",lambda q:q["program_status"]=="ready" and not q["has_keep_channel"]),
                           ("fallback_original20",lambda q:q["program_status"]!="ready")):
        wanted={q["query_id"] for q in queries if predicate(q)}
        subsets[name]={"query_count":len(wanted),"policies":{policy:{
            "mean_ap10":mean([r["ap10"] for r in policy_entries[policy] if r["query_id"] in wanted]),
            "explicit_negative_rate10":mean([r["explicit_negative_rate10"] for r in policy_entries[policy] if r["query_id"] in wanted]),
            "logical_judgments":sum(r["logical_judgments"] for r in policy_entries[policy] if r["query_id"] in wanted)}
            for policy in POLICIES},"worst_wording_claim":False}
    require(summaries["change_keep_min"]["logical_judgments"]==summaries["joint_mean_matched"]["logical_judgments"]
            ==summaries["joint_min_matched"]["logical_judgments"]==1040,
            "Main and matched joint budgets differ")
    return {"query_count":36,"component_count":6,"ready_query_count":29,"ready_with_keep_query_count":16,
            "fallback_query_count":7,"summaries":summaries,"contrasts":contrasts,"eligibility_conditions":gate,
            "eligible_for_larger_semantic_study":all(gate.values()),"pilot_eligibility_is_superiority_or_efficiency_confirmation":False,
            "subset_diagnostics":subsets,"baseline_probability_vs_margin_ranking_difference_count":baseline_order_diff,
            "cost_accounting":{"new_physical_semantic_forwards":1800,"new_semantic_image_presentations":3600,
                "main_new_channel_judgments":900,"joint_control_new_judgments":900,"reused_fallback_judgments":140,
                "main_logical_judgments":1040,"matched_joint_logical_judgments":1040,"matched_joint_min_logical_judgments":1040,"joint_single_logical_judgments":720,
                "neural_planning_calls":0,"planning_latency_measured":False,"per_policy_deployment_latency_measured":False},
            "scope":"Six previously observed development components. AI-authored programs; point diagnostics only, no confidence intervals or fresh confirmation."},per_query,components,sorted(diagnostics,key=lambda r:r["context_id"])


def write_exact(path,data,jsonl=False):
    payload=("".join(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n" for row in data) if jsonl
             else json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    path=Path(path)
    require(not path.exists() or path.read_text()==payload,"Refuse to overwrite changed analysis artifact: "+str(path))
    path.write_text(payload)


def verify_protocol(path,digest):
    require(sha(path)==digest,"Semantic protocol digest differs")
    protocol=read(path); bound=set()
    for artifact in protocol["source_artifacts"]:
        p=Path(artifact["path"]); p=p if p.is_absolute() else ROOT/p
        require(sha(p)==artifact["sha256"],"Frozen source changed: "+str(p)); bound.add(p.resolve())
    require(Path(__file__).resolve() in bound,"Semantic protocol must bind this analyzer")
    return protocol,bound


def resolve(path):
    path=Path(path)
    return (path if path.is_absolute() else ROOT/path).resolve()


def verify_source_artifacts(artifacts):
    indexed={}
    for artifact in artifacts:
        path=resolve(artifact["path"])
        require(path not in indexed and sha(path)==artifact["sha256"],"Changed or duplicate source artifact: "+str(path))
        indexed[path]=artifact["sha256"]
    return indexed


def validate_prepared(directory):
    """Read-only design checks; deliberately does not read baseline outputs."""
    directory=Path(directory).resolve(); manifest=read(directory/"manifest.json")
    verify_source_artifacts(manifest["source_artifacts"])
    queries=rows(directory/"queries.jsonl"); contexts=rows(directory/"inputs.jsonl")
    require(len(queries)==36 and len({q["query_id"] for q in queries})==36,"Incomplete semantic query metadata")
    groups=Counter(q["component_id"] for q in queries)
    require(len(groups)==6 and set(groups.values())=={6},"Semantic metadata must retain every wording")
    programs=rows(resolve(manifest["programs_path"])); program_by={p["query_id"]:p for p in programs}
    require(len(programs)==len(program_by)==36 and set(program_by)=={q["query_id"] for q in queries},"Program/query identity mismatch")
    precision_queries={q["query_id"]:q for q in rows(ROOT/"results/precision_probe/queries.jsonl")}
    expected=[]
    for query in queries:
        program=program_by[query["query_id"]]; original=precision_queries[query["query_id"]]
        require(query["program_sha256"]==fingerprint(program) and query["program_status"]==program["status"]
                and query["has_keep_channel"] is (program["status"]=="ready" and bool(program["required_keeps"])),"Program status/hash changed")
        for field in ("query_id","component_id","intent_id","reference_signature","instruction","reference_image_path"):
            require(query[field]==original[field],"Original semantic source field changed: "+field)
        require(query["candidate_ids"]==original["candidate_ids"][:20]
                and query["candidate_images"]=={cid:original["candidate_images"][cid] for cid in query["candidate_ids"]}
                and set(query["positives"])==set(original["positives"])
                and set(query["negatives"])==set(original["negatives"]),"Fixed pool or public labels changed")
        for rank,candidate in enumerate(query["candidate_ids"],1):
            for channel in channels_for(query):
                expected.append({"context_id":f"{query['query_id']}:{rank:02d}:{channel}",
                    **{field:query[field] for field in ("query_id","component_id","intent_id","reference_signature","instruction")},
                    "reference":query["reference_image_path"],"candidate":query["candidate_images"][candidate],
                    "candidate_id":candidate,"retrieval_rank":rank,"channel":channel,"program_sha256":query["program_sha256"]})
    expected.sort(key=lambda c:c["context_id"])
    require(contexts==expected and len(contexts)==1800,"Planned contexts are not the exact four-channel allocation")
    require(dict(Counter(c["channel"] for c in contexts))==CHANNEL_COUNTS,"Channel call count changed")
    require(sum(q["program_status"]=="ready" for q in queries)==29 and sum(q["has_keep_channel"] for q in queries)==16,
            "Readiness counts changed")
    require(manifest["query_ids"]==sorted(q["query_id"] for q in queries) and manifest["expected_judgments"]==1800
            and manifest["channel_counts"]==CHANNEL_COUNTS,"Central descriptor is inconsistent")
    physical=sorted(contexts,key=lambda c:(hashlib.sha256(f"change-keep-pilot-context-v1:{c['context_id']}".encode()).hexdigest(),c["context_id"]))
    require(len(manifest["shards"])==4,"Require all four physical shards")
    for i,shard in enumerate(manifest["shards"]):
        wanted=sorted(physical[i::4],key=lambda c:c["context_id"])
        require(shard["shard_id"]==i and len(wanted)==450 and rows(shard["inputs_path"])==wanted
                and shard["context_ids"]==[c["context_id"] for c in wanted],"Physical shard assignment changed")
        descriptor=read(shard["manifest_path"])
        require(descriptor["context_ids"]==shard["context_ids"] and descriptor["central_directory"]==str(directory),"Shard descriptor differs")
        verify_source_artifacts(descriptor["source_artifacts"])
    return manifest,queries,contexts


def validate_baseline_closure(directory,manifest,bound=None):
    """Require real, independently audited baseline output before analysis."""
    directory=Path(directory).resolve(); closure_path=directory/"baseline_closure.json"
    closure=read(closure_path); descriptor=read(directory/"baseline_descriptor.json")
    require(set(closure)=={"status","precision_protocol_sha256","readout","query_ids","expected_judgments",
                          "precision_analysis","precision_independent_audit","cache_paths","source_artifacts"},"Unexpected baseline closure fields")
    precision=ROOT/"results/precision_probe"; precision_protocol=precision/"protocol.json"
    require(closure["status"]=="PASS" and closure["readout"]=="full_bf16" and closure["expected_judgments"]==1800
            and closure["query_ids"]==manifest["query_ids"] and len(closure["cache_paths"])==4
            and len({resolve(p) for p in closure["cache_paths"]})==4
            and {resolve(p) for p in closure["cache_paths"]}=={resolve(p) for p in descriptor["cache_paths"]},"Baseline closure population/profile differs")
    require(closure["precision_protocol_sha256"]==sha(precision_protocol)
            ==precision_protocol.with_suffix(".sha256").read_text().split()[0],"Baseline precision protocol changed")
    artifacts=verify_source_artifacts(closure["source_artifacts"])
    needed={precision_protocol.resolve(),*(resolve(p) for p in closure["cache_paths"])}
    summaries={}
    for role,filename in (("precision_analysis","analysis_summary.json"),("precision_independent_audit","independent_audit.json")):
        item=closure[role]; path=resolve(item["path"])
        require(path==(precision/filename).resolve() and sha(path)==item["sha256"],"Baseline result path/hash differs")
        needed.add(path); summaries[role]=read(path)
    require(needed<=set(artifacts),"Closure omits raw baselines or audited result dependencies")
    primary=summaries["precision_analysis"]; audit=summaries["precision_independent_audit"]
    require(primary["status"]==audit["status"]=="PASS" and primary["protocol_sha256"]==closure["precision_protocol_sha256"]
            and audit["protocol_sha256"]==closure["precision_protocol_sha256"]
            and audit["analysis_sha256"]==sha(precision/"analysis_summary.json"),"Fresh baseline lacks completed matching analysis/audit")
    require(audit["queries"]==36 and audit["new_physical_forward_evaluations"]==1800,"Audited baseline population differs")
    for flag in ("actual_final_states_and_checkpoint_rows_verified","selected_FP32_dot_products_independently_checked",
                 "all_rankings_quality_metrics_and_gate_reconstructed"):
        require(audit[flag] is True,"Fresh baseline reconstruction incomplete")
    for path,digest in verify_source_artifacts(primary["source_artifacts"]).items():
        require(artifacts.get(path)==digest,"Baseline closure omits analyzed raw artifact")
    if bound is not None:
        require(closure_path.resolve() in bound and needed<=bound,"Semantic collection protocol does not bind the actual baseline closure/results")
    records=[]
    for path in closure["cache_paths"]:
        records.extend(rows(path))
    require(len(records)==1800 and {r["query_id"] for r in records}==set(manifest["query_ids"]),"Incomplete actual fresh baseline")
    return records,closure


def inspect_shard(shard,directory,protocol_digest):
    directory=Path(directory).resolve(); cache=resolve(shard["cache_path"])
    paths={name:Path(str(cache)+suffix) for name,suffix in (
        ("cache",""),("journal",".judgments.jsonl"),("batches",".batches.jsonl"),
        ("provenance",".provenance.json"),("summary",".summary.json"),("processes",".processes.jsonl"))}
    observed=rows(cache); planned=rows(shard["inputs_path"])
    require(len(observed)==len(planned)==450 and observed==rows(paths["journal"]),"Cache incomplete or differs from durable journal")
    require(rows(paths["batches"])==[r["batch_stats"] for r in observed],"Batch ledger differs from actual observations")
    central=read(directory/"manifest.json"); provenance=read(paths["provenance"])
    config=provenance["configuration"]; run=fingerprint(config)
    prompt_path=ROOT/"prompts/change_keep_v1.json"; prompt=read(prompt_path)
    integrity_path=resolve(central.get("model_integrity_path","results/precision_probe/model_integrity.json")); integrity=read(integrity_path)
    pins=read(directory/"all_images.json"); wanted=sorted({c[field] for c in planned for field in ("reference","candidate")})
    expected={"model_id":MODEL_ID,"model_revision":REVISION,"model_path":str(Path(integrity["model_path"]).resolve()),
              "dtype":"bfloat16","attention_implementation":"sdpa","seed":586,"min_pixels":200704,"max_pixels":401408,
              "batch_size":1,"max_input_tokens":8192,"scoring_head":"original_full_vocabulary_bfloat16","channel_names":list(CHANNELS),
              "protocol_sha256":protocol_digest,"manifest_sha256":sha(shard["manifest_path"]),"inputs_sha256":sha(shard["inputs_path"]),
              "baseline_closure_sha256":sha(directory/"baseline_closure.json"),
              "precision_protocol_sha256":read(directory/"baseline_closure.json")["precision_protocol_sha256"],
              "programs_sha256":sha(resolve(central["programs_path"])),"prompt_sha256":sha(prompt_path),
              "model_integrity_sha256":sha(integrity_path),"collector_sha256":sha(ROOT/"scripts/run_change_keep_pilot.py"),
              "scorer_sha256":sha(ROOT/"src/change_keep_verifier.py"),"program_validator_sha256":sha(ROOT/"src/change_keep_program.py"),
              "frozen_loader_sha256":sha(ROOT/"scripts/run_local_verifier.py"),
              "packages":{"torch":"2.5.1+cu121","transformers":"4.57.3","Pillow":"13.0.0"},"prompt":prompt,
              "shard_id":shard["shard_id"],"images":{path:pins[path] for path in wanted},"expected_judgments":450,
              "program_generation_neural_calls":0,"planning_latency_measured":False}
    require(config==expected and provenance["run_fingerprint"]==run,"Semantic configuration/run fingerprint changed")
    runtime=provenance["runtime"]
    require(runtime["torch"]==expected["packages"]["torch"] and runtime["transformers"]==expected["packages"]["transformers"]
            and runtime.get("tf32_allowed") is False and isinstance(runtime.get("bf16_reduced_precision_reduction"),bool),"Actual semantic runtime changed")
    events=rows(paths["processes"]); starts={}; terminals={}; loaded={}; active=None
    for event in events:
        require(event["run_fingerprint"]==run and event["shard_id"]==shard["shard_id"],"Process ledger run identity changed")
        pid=event["process_id"]
        if event["event"]=="start":
            require(active is None and pid not in starts,"Overlapping or duplicate process start")
            starts[pid]=event; active=pid
        elif event["event"]=="model_loaded":
            require(active==pid and pid not in loaded,"Loaded event lacks one active start")
            actual_runtime=event["runtime"]
            require({k:v for k,v in actual_runtime.items() if k!="model_load_seconds"}
                    =={k:v for k,v in runtime.items() if k!="model_load_seconds"},"Resumed model execution runtime changed")
            require(finite(actual_runtime["model_load_seconds"],"model load seconds")>=0,"Negative model load time")
            loaded[pid]=event
        elif event["event"] in ("complete","failed"):
            require(active==pid and pid not in terminals,"Terminal event lacks one active start")
            terminals[pid]=event; active=None
        else:
            raise ValueError("Unknown semantic process ledger event")
    require(active is None and starts and set(starts)==set(terminals),"Semantic process ledger has incomplete physical run")
    per_process=Counter(); seen=set()
    for offset,(row,context) in enumerate(zip(observed,planned)):
        require(set(row)==set(context)|{"run_fingerprint","input_fingerprint","result","batch_stats"}
                and all(row[k]==v for k,v in context.items()) and row["input_fingerprint"]==fingerprint(context)
                and row["run_fingerprint"]==run and row["context_id"] not in seen,"Actual input/run/program provenance mismatch")
        seen.add(row["context_id"]); result=row["result"]; validate_binary_result(result)
        require(result["channel"]==context["channel"] and result["program_sha256"]==context["program_sha256"]
                and re.fullmatch("[0-9a-f]{64}",result["rendered_prompt_sha256"]),"Actual prompt/channel/program evidence missing")
        require(result["bf16_reduced_precision_reduction"]==runtime["bf16_reduced_precision_reduction"],"BF16 reduction mode changed within run")
        tokens=result["input_tokens"]; grids=result["image_grid_thw"]
        require(isinstance(tokens,int) and not isinstance(tokens,bool) and 0<tokens<=8192,"Actual input token budget violated")
        require(isinstance(grids,list) and len(grids)==2 and all(isinstance(g,list) and len(g)==3
                and all(isinstance(x,int) and not isinstance(x,bool) and x>0 for x in g) for g in grids),"Actual context must contain two positive image grids")
        stats=row["batch_stats"]; pid=stats["process_id"]
        require(pid in starts and pid in loaded and stats["batch_offset"]==offset and stats["batch_size"]==stats["upstream_forward_count"]==1,
                "Context does not correspond to one loaded physical process and original forward")
        per_process[pid]+=1
        for field in ("preprocessing_seconds","gpu_forward_and_readout_seconds","total_scorer_wall_seconds"):
            require(finite(stats[field],field)>=0,"Negative actual runtime observation")
    completed=0
    for pid,start in starts.items():
        require(start["already_complete"]==completed and start["pending"]==450-completed,"Resume start counts differ from actual journal prefix")
        completed+=per_process[pid]
        if terminals[pid]["event"]=="complete":
            require(terminals[pid]["new_upstream_forwards"]==per_process[pid],"Completed process count differs")
    require(completed==450,"Physical process counts do not account for every context")
    summary=read(paths["summary"])
    require(summary["event"]=="complete" and summary["successful_contexts"]==summary["expected"]==450
            and summary["actual_new_upstream_forwards"]==450 and summary["actual_new_image_presentations"]==900
            and summary["run_fingerprint"]==run,"Actual semantic collection summary incomplete")
    return observed,run,[{"path":str(path),"sha256":sha(path)} for path in paths.values()],{
        "shard_id":shard["shard_id"],"actual_new_upstream_forwards":450,"actual_new_image_presentations":900,
        "physical_process_count":len(starts),"failed_process_count":sum(e["event"]=="failed" for e in terminals.values()),
        "sum_preprocessing_seconds":math.fsum(r["batch_stats"]["preprocessing_seconds"] for r in observed),
        "sum_gpu_forward_and_readout_seconds":math.fsum(r["batch_stats"]["gpu_forward_and_readout_seconds"] for r in observed),
        "maximum_input_tokens":max(r["result"]["input_tokens"] for r in observed),
        "full_vocab_allowed_greedy_count":sum(r["result"]["global_greedy_is_allowed"] for r in observed),
        "mean_full_vocab_answer_mass":mean([r["result"]["label_mass"] for r in observed]),"last_process_wall_seconds":summary["wall_seconds"],
        "runtime":runtime}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=ROOT/"results/change_keep_pilot")
    parser.add_argument("--protocol",type=Path,default=ROOT/"results/change_keep_pilot/protocol.json")
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--validate-design-only",action="store_true")
    args=parser.parse_args(); directory=args.directory.resolve()
    manifest,queries,contexts=validate_prepared(directory)
    if args.validate_design_only:
        print(json.dumps({"status":"PASS","queries":36,"components":6,"new_contexts_planned":1800,
                          "channel_counts":CHANNEL_COUNTS,"fallback_query_count":7,
                          "baseline_outputs_read":False,"neural_inference_performed":False},indent=2))
        return
    digest=args.protocol_sha256 or args.protocol.with_suffix(".sha256").read_text().split()[0]
    _,bound=verify_protocol(args.protocol,digest)
    require({directory/name for name in ("manifest.json","queries.jsonl","inputs.jsonl","all_images.json","programs_reviewed.jsonl","baseline_closure.json")}<=bound,
            "Semantic protocol omits central preparation inputs")
    baseline,closure=validate_baseline_closure(directory,manifest,bound)
    records=[]; runs=[]; source_artifacts=[]; runtime=[]
    for shard in manifest["shards"]:
        observed,run,sources,measured=inspect_shard(shard,directory,digest)
        records.extend(observed); runs.append(run); source_artifacts.extend(sources); runtime.append(measured)
    require(len(set(runs))==4,"Four physical shards must have distinct bound configurations")
    analysis,rankings,components,channels=analyze_records(queries,contexts,records,baseline)
    analysis.update({"status":"PASS","document_date":"2026-11-23","protocol_sha256":digest,
                     "baseline_closure_sha256":sha(directory/"baseline_closure.json"),
                     "precision_protocol_sha256":closure["precision_protocol_sha256"],"source_artifacts":source_artifacts,
                     "runtime_observations":runtime,"new_quality_improvement_established":False,
                     "all_source_hashes_verified_before_and_after":True})
    verify_protocol(args.protocol,digest); verify_source_artifacts(source_artifacts)
    validate_baseline_closure(directory,manifest,bound)
    write_exact(directory/"analysis_summary.json",analysis)
    write_exact(directory/"policy_rankings.jsonl",rankings,True)
    write_exact(directory/"component_metrics.jsonl",components,True)
    write_exact(directory/"channel_diagnostics.jsonl",channels,True)
    print(json.dumps({"status":"PASS","eligible_for_larger_semantic_study":analysis["eligible_for_larger_semantic_study"],
                      "analysis_path":str(directory/"analysis_summary.json")},indent=2))


if __name__=="__main__":
    main()
