#!/usr/bin/env python3
"""Analyze three same-state readouts in a six-component precision probe.

The full-vocabulary BF16 and selected-row BF16 controls separate a matrix-
shape/kernel change from the selected-row FP32 arithmetic intervention. No
confidence interval or improvement claim is inferred from this small panel.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter,defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from prepare_precision_probe import READOUTS, fingerprint, read_rows, sha, write_exact

DEPTHS=(20,50)
TOLERANCE=1e-12


def require(condition,message):
    if not condition:
        raise ValueError(message)


def mean(values):
    return math.fsum(values)/len(values)


def finite(value,name):
    require(not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value),f"Invalid finite number: {name}")
    return float(value)


def sigmoid(margin):
    margin=finite(margin,"margin")
    if margin>=0:
        return 1/(1+math.exp(-margin))
    value=math.exp(margin)
    return value/(1+value)


def stable_order(values,depth):
    require(depth in DEPTHS and len(values)==50,"Require50 margins and declared depth")
    values=[finite(v,"ranking margin") for v in values]
    return sorted(range(depth),key=lambda i:(-values[i],i))


def tied_pairs(values):
    return sum(count*(count-1)//2 for count in Counter(values).values())


def measure(ranking,positives,negatives):
    positive=set(positives); negative=set(negatives)
    require(positive and not positive&negative,"Missing or overlapping known labels")
    hit=0; terms=[]
    for rank,cid in enumerate(ranking[:10],1):
        if cid in positive:
            hit+=1; terms.append(hit/rank)
    return {"ap10":math.fsum(terms)/min(10,len(positive)),
            "explicit_negative_rate10":sum(cid in negative for cid in ranking[:10])/10,
            "unjudged_rate10":sum(cid not in positive and cid not in negative for cid in ranking[:10])/10}


def validate_payload(payload,shape):
    require(isinstance(payload,dict) and payload.get("dtype")=="bfloat16" and payload.get("shape")==shape
            and payload.get("byteorder")=="little","Stored tensor payload profile differs")
    data=base64.b64decode(payload["base64"],validate=True)
    require(len(data)==2*math.prod(shape) and hashlib.sha256(data).hexdigest()==payload.get("sha256"),
            "Stored tensor payload bytes/shape/hash differ")
    return data


def validate_result(result):
    require(isinstance(result,dict) and set(result["readouts"])==set(READOUTS),"Require exactly three readouts")
    for name,record in result["readouts"].items():
        t=finite(record["true_logit"],name+" True logit"); f=finite(record["false_logit"],name+" False logit")
        margin=finite(record["margin"],name+" margin"); score=finite(record["score"],name+" support")
        require(abs(margin-(t-f))<=TOLERANCE,"Stored margin differs from answer-logit difference")
        require(0<=score<=1 and abs(score-sigmoid(margin))<=TOLERANCE,"Stored support differs from conditional binary score")
    for field in ("same_hidden_state","tf32_disabled","fp32_autocast_disabled","head_bias_is_none"):
        require(result.get(field) is True,f"Paired numerical invariant failed: {field}")
    require(result.get("hidden_dtype")=="torch.bfloat16" and result.get("row_bf16_dtype")=="torch.bfloat16"
            and result.get("row_fp32_dtype")=="torch.float32" and result.get("full_vocab_dtype")=="torch.bfloat16",
            "Readout or upstream dtype differs from the specified intervention")
    shape=result.get("hidden_shape")
    require(isinstance(shape,list) and len(shape)==3 and shape[:2]==[1,1]
            and isinstance(shape[2],int) and not isinstance(shape[2],bool) and shape[2]>0,"Invalid same-state shape")
    require(isinstance(result.get("hidden_device"),str) and result["hidden_device"].startswith("cuda"),"Hidden state is not on CUDA")
    for field in ("hidden_sha256","weight_rows_sha256"):
        require(isinstance(result.get(field),str) and re.fullmatch("[0-9a-f]{64}",result[field]),f"Missing state/weight proof: {field}")
    validate_payload(result.get("hidden_state",{}),shape)
    require(result["hidden_state"]["sha256"]==result["hidden_sha256"],"Stored final-state evidence differs from shared-state hash")
    ids=result["label_token_ids"]
    require(isinstance(ids,dict) and set(ids)=={"True","False"} and len(set(ids.values()))==2
            and all(isinstance(i,int) and not isinstance(i,bool) and i>=0 for i in ids.values()),"Invalid answer-token IDs")
    vocabulary=result["full_vocab_size"]
    require(isinstance(vocabulary,int) and not isinstance(vocabulary,bool) and vocabulary>max(ids.values()),"Invalid full vocabulary size")
    lse=finite(result["full_vocab_logsumexp"],"full vocabulary logsumexp")
    full=result["readouts"]["full_bf16"]
    require(abs(finite(result["true_logprob"],"True logprob")-(full["true_logit"]-lse))<1e-5
            and abs(finite(result["false_logprob"],"False logprob")-(full["false_logit"]-lse))<1e-5,"Baseline label log probabilities inconsistent")
    mass=finite(result["label_mass"],"label mass")
    require(0<=mass<=1+1e-6 and abs(mass-(math.exp(result["true_logprob"])+math.exp(result["false_logprob"])))<1e-6,"Baseline label mass inconsistent")
    greedy=result["global_greedy_token_id"]
    require(isinstance(greedy,int) and not isinstance(greedy,bool) and 0<=greedy<vocabulary,"Invalid global greedy token")
    require(result["global_greedy_is_allowed"] is (greedy in ids.values()),"Greedy-label format flag inconsistent")
    require(finite(result["global_greedy_logit"],"global greedy logit")>=max(full["true_logit"],full["false_logit"])-1e-6,
            "Global greedy logit is below an observed answer logit")
    return result


def analyze_records(queries,inputs,records):
    require(len(queries)==36 and len(inputs)==len(records)==1800,"Require complete36-query/1800-forward precision panel")
    by_query={q["query_id"]:q for q in queries}
    require(len(by_query)==36,"Duplicate query metadata")
    components=Counter(q["component_id"] for q in queries)
    require(len(components)==6 and set(components.values())=={6},"All six wordings must stay in each component")
    expected={r["judgment_id"]:r for r in inputs}
    require(len(expected)==1800,"Duplicate planned judgment")
    indexed={}; row_weight_hashes=set(); label_ids=set(); state_hashes=set()
    for row in records:
        identity=row.get("judgment_id")
        require(identity in expected and identity not in indexed,"Unexpected or duplicate collected judgment")
        source=expected[identity]
        require(all(row.get(k)==v for k,v in source.items()),"Collected judgment identity/input differs")
        require(row.get("input_fingerprint")==fingerprint(source),"Input fingerprint differs")
        result=validate_result(row["result"])
        stats=row.get("batch_stats",{})
        require(stats.get("upstream_forward_count")==1 and stats.get("readout_count")==3,"Each observation must be one forward/three readouts")
        indexed[identity]=row
        row_weight_hashes.add(result["weight_rows_sha256"])
        label_ids.add(tuple(sorted(result["label_token_ids"].items())))
        state_hashes.add(result["hidden_sha256"])
    require(len(row_weight_hashes)==1 and len(label_ids)==1,"Model answer weights or answer IDs changed within probe")
    require(set(indexed)==set(expected),"Missing collected judgments")
    policy_metrics=defaultdict(list); per_query=[]; historical=[]
    pairwise_margin_diffs={f"{a}_minus_{b}":0. for a,b in itertools.combinations(READOUTS,2)}
    for qid,query in sorted(by_query.items()):
        ids=query["candidate_ids"]
        require(len(ids)==50 and len(set(ids))==50,"Require50 distinct candidate identities")
        collected=[indexed[f"{qid}:{rank:02d}"] for rank in range(1,51)]
        require([r["candidate_id"] for r in collected]==ids
                and [r["retrieval_rank"] for r in collected]==list(range(1,51)),"Candidate sequence changed")
        margins={name:[r["result"]["readouts"][name]["margin"] for r in collected] for name in READOUTS}
        supports={name:[r["result"]["readouts"][name]["score"] for r in collected] for name in READOUTS}
        for a,b in itertools.combinations(READOUTS,2):
            key=f"{a}_minus_{b}"
            pairwise_margin_diffs[key]=max(pairwise_margin_diffs[key],max(abs(x-y) for x,y in zip(margins[a],margins[b])))
        for depth in DEPTHS:
            rankings={name:[ids[i] for i in stable_order(margins[name],depth)] for name in READOUTS}
            for name in READOUTS:
                order=stable_order(margins[name],depth)
                support_order=sorted(range(depth),key=lambda i:(-supports[name][i],i))
                measured=measure(rankings[name],query["positives"],query["negatives"])
                entry={"query_id":qid,"component_id":query["component_id"],"depth":depth,"readout":name,
                       "ranking":rankings[name],**measured,
                       "unique_margin_levels":len(set(margins[name][:depth])),
                       "tied_candidate_pairs":tied_pairs(margins[name][:depth]),
                       "boundary10_11_tied":margins[name][order[9]]==margins[name][order[10]],
                       "maximum_margin_tied":sum(v==max(margins[name][:depth]) for v in margins[name][:depth])>1,
                       "support_sort_ranking_differs":order!=support_order,
                       "endpoint_support_count":sum(v in (0.,1.) for v in supports[name][:depth])}
                policy_metrics[(depth,name)].append(entry); per_query.append(entry)
            historical_scores=query["historical_original_scores"]
            old_order=sorted(range(depth),key=lambda i:(-historical_scores[i],i))
            historical.append({"query_id":qid,"component_id":query["component_id"],"depth":depth,
                               "fresh_full_bf16_max_abs_support_difference":max(abs(supports["full_bf16"][i]-historical_scores[i]) for i in range(depth)),
                               "ranking_differs_from_historical_cache":rankings["full_bf16"]!=[ids[i] for i in old_order],
                               "scope":"Fresh-versus-historical numerical context only; not the paired precision effect."})
    summaries={}; component_rows=[]
    for depth in DEPTHS:
        summaries[str(depth)]={}
        for name in READOUTS:
            rows=policy_metrics[(depth,name)]; grouped=defaultdict(list)
            for row in rows:
                grouped[row["component_id"]].append(row)
            minima=[]
            for component,values in sorted(grouped.items()):
                result={"component_id":component,"depth":depth,"readout":name,
                        "mean_ap10":mean([r["ap10"] for r in values]),"worst_wording_ap10":min(r["ap10"] for r in values),
                        "explicit_negative_rate10":mean([r["explicit_negative_rate10"] for r in values]),
                        "unjudged_rate10":mean([r["unjudged_rate10"] for r in values])}
                component_rows.append(result); minima.append(result["worst_wording_ap10"])
            summaries[str(depth)][name]={"mean_ap10":mean([r["ap10"] for r in rows]),
                "worst_wording_ap10":mean(minima),"explicit_negative_rate10":mean([r["explicit_negative_rate10"] for r in rows]),
                "unjudged_rate10":mean([r["unjudged_rate10"] for r in rows]),
                "tied_candidate_pairs":sum(r["tied_candidate_pairs"] for r in rows),
                "boundary10_11_tie_query_count":sum(r["boundary10_11_tied"] for r in rows),
                "maximum_margin_tie_query_count":sum(r["maximum_margin_tied"] for r in rows),
                "mean_unique_margin_levels":mean([r["unique_margin_levels"] for r in rows]),
                "support_sort_ranking_diff_query_count":sum(r["support_sort_ranking_differs"] for r in rows),
                "endpoint_support_count":sum(r["endpoint_support_count"] for r in rows)}
    comparisons={}
    for depth in DEPTHS:
        comparisons[str(depth)]={}
        for a,b in itertools.combinations(READOUTS,2):
            left=policy_metrics[(depth,a)]; right=policy_metrics[(depth,b)]
            comparisons[str(depth)][f"{b}_minus_{a}"]={
                "mean_ap10_delta":summaries[str(depth)][b]["mean_ap10"]-summaries[str(depth)][a]["mean_ap10"],
                "worst_wording_ap10_delta":summaries[str(depth)][b]["worst_wording_ap10"]-summaries[str(depth)][a]["worst_wording_ap10"],
                "explicit_negative_rate10_delta":summaries[str(depth)][b]["explicit_negative_rate10"]-summaries[str(depth)][a]["explicit_negative_rate10"],
                "full_ranking_changed_query_count":sum(x["ranking"]!=y["ranking"] for x,y in zip(left,right)),
                "top10_ranking_changed_query_count":sum(x["ranking"][:10]!=y["ranking"][:10] for x,y in zip(left,right)),
                "ap_helped_query_count":sum(y["ap10"]>x["ap10"]+TOLERANCE for x,y in zip(left,right)),
                "ap_harmed_query_count":sum(y["ap10"]<x["ap10"]-TOLERANCE for x,y in zip(left,right))}
    technical={"k50_fp32_tied_pairs_strictly_fewer_than_two_row_bf16":summaries["50"]["two_row_fp32"]["tied_candidate_pairs"]<summaries["50"]["two_row_bf16"]["tied_candidate_pairs"],
               "k50_fp32_full_ranking_differs_on_at_least_one_query":comparisons["50"]["two_row_fp32_minus_two_row_bf16"]["full_ranking_changed_query_count"]>=1}
    guards={}
    for depth in DEPTHS:
        candidate=summaries[str(depth)]["two_row_fp32"]; reference=summaries[str(depth)]["full_bf16"]
        guards[f"k{depth}_mean_ap_not_lower_than_fresh_full_bf16"] = candidate["mean_ap10"]+TOLERANCE>=reference["mean_ap10"]
        guards[f"k{depth}_observed_worst_wording_ap_not_lower"] = candidate["worst_wording_ap10"]+TOLERANCE>=reference["worst_wording_ap10"]
        guards[f"k{depth}_explicit_negative_exposure_not_higher"] = candidate["explicit_negative_rate10"]<=reference["explicit_negative_rate10"]+TOLERANCE
    return {"query_count":36,"component_count":6,"new_pointwise_forwards":1800,"answer_readouts":5400,
            "summaries":summaries,"paired_comparisons":comparisons,"maximum_absolute_margin_differences":pairwise_margin_diffs,
            "technical_gate":technical,"quality_guards":guards,"eligible_for_larger_precision_study":all(technical.values()) and all(guards.values()),
            "eligibility_is_quality_superiority_or_efficiency_success":False,
            "model_weights_row_sha256":next(iter(row_weight_hashes)),"answer_token_ids":dict(next(iter(label_ids))),
            "unique_hidden_state_sha256_count":len(state_hashes),
            "historical_context":{"maximum_abs_support_difference":max(r["fresh_full_bf16_max_abs_support_difference"] for r in historical),
                                  "ranking_changed_query_depth_count":sum(r["ranking_differs_from_historical_cache"] for r in historical)},
            "scope":"Six observed development components, paired same-state instrumentation pilot. Point estimates only; no confidence intervals, untouched confirmation or measured efficiency gain."},per_query,component_rows,historical


def verify_protocol(path,expected):
    path=Path(path)
    require(sha(path)==expected,"Precision protocol digest differs")
    protocol=json.loads(path.read_text())
    bound=set()
    for item in protocol["source_artifacts"]:
        p=Path(item["path"]); p=p if p.is_absolute() else ROOT/p
        require(sha(p)==item["sha256"],f"Frozen precision source changed: {p}"); bound.add(p.resolve())
    require(Path(__file__).resolve() in bound,"Protocol must bind this analysis implementation")
    return protocol


def inspect_shard(shard,directory,protocol_digest):
    """Close actual cache, durable journal, source profile and shared weights."""
    cache=Path(shard["cache_path"])
    paths={name:Path(str(cache)+suffix) for name,suffix in
           (("cache",""),("journal",".judgments.jsonl"),("batches",".batches.jsonl"),
            ("provenance",".provenance.json"),("summary",".summary.json"),
            ("weights",".head_weights.json"),("processes",".processes.jsonl"))}
    rows=read_rows(cache); planned=read_rows(shard["inputs_path"])
    require(len(rows)==len(planned)==450 and rows==read_rows(paths["journal"]),"Cache is incomplete or differs from its durable actual journal")
    require(read_rows(paths["batches"])==[r["batch_stats"] for r in rows],"Actual batch ledger differs from judgments")
    provenance=json.loads(paths["provenance"].read_text()); config=provenance["configuration"]
    run=fingerprint(config)
    require(provenance["run_fingerprint"]==run,"Shard run fingerprint does not bind its configuration")
    expected={"model_id":"Qwen/Qwen2.5-VL-7B-Instruct","model_revision":"cc594898137f460bfe9f0759e9844b3ce807cfb5",
              "dtype":"bfloat16","attention_implementation":"sdpa","seed":586,"batch_size":1,
              "min_pixels":200704,"max_pixels":401408,"max_input_tokens":8192,
              "readout_names":list(READOUTS),"readouts_per_upstream_forward":3,
              "protocol_sha256":protocol_digest,"manifest_sha256":sha(shard["manifest_path"]),
              "inputs_sha256":sha(shard["inputs_path"]),"model_integrity_sha256":sha(directory/"model_integrity.json"),
              "collector_sha256":sha(ROOT/"scripts/run_precision_probe.py"),
              "scorer_sha256":sha(ROOT/"src/paired_precision_verifier.py"),
              "frozen_loader_sha256":sha(ROOT/"scripts/run_local_verifier.py"),
              "packages":{"torch":"2.5.1+cu121","transformers":"4.57.3","Pillow":"13.0.0"},
              "shard_id":shard["shard_id"],"query_count":9,"expected_judgments":450}
    require(all(config.get(key)==value for key,value in expected.items()),"Actual shard model/execution/source profile differs")
    integrity=json.loads((directory/"model_integrity.json").read_text())
    require(Path(config["model_path"]).resolve()==Path(integrity["model_path"]).resolve(),"Collected checkpoint path differs")
    # Read the original prompt as a constant without importing the collector.
    import run_local_verifier as frozen_loader
    require(config["system_prompt"]==frozen_loader.SYSTEM_PROMPT,"Pointwise system prompt changed")
    pins=json.loads((directory/"all_images.json").read_text())
    wanted={r[field] for r in planned for field in ("reference","candidate")}
    require(config["images"]=={path:pins[path] for path in sorted(wanted)},"Actual shard image proof differs from prepared image bytes")
    header=json.loads(paths["weights"].read_text())
    require(header["schema"]=="precision-head-weights-v1" and header["run_fingerprint"]==run
            and header["model_id"]==expected["model_id"] and header["model_revision"]==expected["model_revision"],
            "Selected weight artifact does not bind the actual model/run")
    weights=header["head_weights"]; require(weights["bias"] is None,"Readout unexpectedly has bias")
    shape=weights["rows"]["shape"]
    require(isinstance(shape,list) and len(shape)==2 and shape[0]==2 and isinstance(shape[1],int) and shape[1]>0,
            "Selected answer weight rows have invalid shape")
    validate_payload(weights["rows"],shape)
    require(provenance["head_weights_artifact_sha256"]==sha(paths["weights"]),"Provenance does not bind published answer weights")
    events=read_rows(paths["processes"])
    starts={e["process_id"]:e for e in events if e["event"]=="start"}
    terminals={e["process_id"]:e for e in events if e["event"] in ("complete","failed")}
    loaded={e["process_id"] for e in events if e["event"]=="model_loaded"}
    require(starts and set(starts)==set(terminals),"Physical process ledger has an unterminated run")
    counts=Counter()
    for offset,(row,source) in enumerate(zip(rows,planned)):
        require(all(row.get(k)==v for k,v in source.items()) and row["run_fingerprint"]==run
                and row["input_fingerprint"]==fingerprint(source),"Actual journal input/run fingerprint differs")
        result=row["result"]; validate_result(result)
        require(result["weight_rows_sha256"]==weights["rows"]["sha256"]
                and result["label_token_ids"]==weights["label_token_ids"] and result["hidden_shape"][-1]==shape[1],
                "Paired readout hidden/weight/token identity differs from shared artifact")
        require(isinstance(result["input_tokens"],int) and not isinstance(result["input_tokens"],bool)
                and 1<=result["input_tokens"]<=8192,"Input token budget violated")
        grids=result["image_grid_thw"]
        require(isinstance(grids,list) and len(grids)==2 and all(isinstance(g,list) and len(g)==3
                and all(isinstance(x,int) and not isinstance(x,bool) and x>0 for x in g) for g in grids),
                "Actual prompt must contain two valid image grids")
        stats=row["batch_stats"]; pid=stats["process_id"]
        require(pid in starts and pid in loaded and stats["batch_offset"]==offset,"Judgment does not match a loaded physical process and input offset")
        counts[pid]+=1
        for field in ("preprocessing_seconds","instrumented_upstream_forward_seconds","two_row_bf16_seconds",
                      "two_row_fp32_seconds","paired_forward_and_evidence_seconds","total_scorer_wall_seconds"):
            require(finite(stats[field],field)>=0,"Negative runtime observation")
    for pid,count in counts.items():
        if terminals[pid]["event"]=="complete":
            require(terminals[pid]["new_upstream_forwards"]==count,"Completed process forward count differs")
    summary=json.loads(paths["summary"].read_text())
    require(summary["event"]=="complete" and summary["actual_upstream_forwards"]==450 and summary["expected"]==450
            and summary["paired_readouts"]==1350 and summary["actual_image_presentations"]==900
            and summary["run_fingerprint"]==run and summary["head_weights_artifact_sha256"]==sha(paths["weights"]),
            "Final actual collection summary is incomplete or inconsistent")
    return rows,run,[{"path":str(p),"sha256":sha(p)} for p in paths.values()],{
        "shard_id":shard["shard_id"],"actual_upstream_forwards":450,"paired_readouts":1350,
        "process_count":len(starts),"failed_process_count":sum(e["event"]=="failed" for e in terminals.values()),
        "last_process_wall_seconds":summary["wall_seconds"],"runtime":provenance["runtime"],
        "sum_preprocessing_seconds":math.fsum(r["batch_stats"]["preprocessing_seconds"] for r in rows),
        "sum_instrumented_upstream_seconds":math.fsum(r["batch_stats"]["instrumented_upstream_forward_seconds"] for r in rows),
        "sum_two_row_bf16_seconds":math.fsum(r["batch_stats"]["two_row_bf16_seconds"] for r in rows),
        "sum_two_row_fp32_seconds":math.fsum(r["batch_stats"]["two_row_fp32_seconds"] for r in rows),
        "maximum_input_tokens":max(r["result"]["input_tokens"] for r in rows),
        "mean_full_vocab_answer_mass":mean([r["result"]["label_mass"] for r in rows]),
        "full_vocab_greedy_allowed_count":sum(r["result"]["global_greedy_is_allowed"] for r in rows)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=ROOT/"results/precision_probe")
    parser.add_argument("--protocol",type=Path,default=ROOT/"results/precision_probe/protocol.json")
    parser.add_argument("--protocol-sha256")
    args=parser.parse_args()
    digest=args.protocol_sha256 or args.protocol.with_suffix(".sha256").read_text().split()[0]
    protocol=verify_protocol(args.protocol,digest)
    directory=args.directory.resolve(); manifest=json.loads((directory/"manifest.json").read_text())
    bound={((Path(item["path"]) if Path(item["path"]).is_absolute() else ROOT/ item["path"]).resolve()) for item in protocol["source_artifacts"]}
    require({directory/name for name in ("manifest.json","queries.jsonl","inputs.jsonl","all_images.json","model_integrity.json")}<=bound,
            "Protocol does not bind the actual central analysis inputs")
    queries=read_rows(directory/"queries.jsonl"); inputs=read_rows(directory/"inputs.jsonl")
    records=[]; run_fingerprints=[]; raw_sources=[]; runtime=[]
    for shard in manifest["shards"]:
        shard_rows,run,artifacts,measured=inspect_shard(shard,directory,digest)
        require({r["query_id"] for r in shard_rows}==set(shard["query_ids"]),"Collected shard query identities differ")
        run_fingerprints.append(run); records.extend(shard_rows); raw_sources.extend(artifacts); runtime.append(measured)
    analysis,rankings,components,historical=analyze_records(queries,inputs,records)
    require(len(set(run_fingerprints))==4,"Each physical shard requires its own run fingerprint")
    analysis.update({"status":"PASS","document_date":"2026-11-23","protocol_sha256":digest,
                     "source_artifacts":raw_sources,"all_source_hashes_verified_before_and_after":True,
                     "runtime_observations":runtime,
                     "new_quality_improvement_established":False,"inference_profile":"Original same-state three-readout precision intervention, not a replacement of the historical cache"})
    verify_protocol(args.protocol,digest)
    for item in raw_sources:
        require(sha(item["path"])==item["sha256"],"Collected cache changed during analysis")
    write_exact(directory/"analysis_summary.json",analysis)
    write_exact(directory/"policy_rankings.jsonl",rankings,True)
    write_exact(directory/"component_metrics.jsonl",components,True)
    write_exact(directory/"historical_context.jsonl",historical,True)
    print(json.dumps({"status":"PASS","eligible_for_larger_precision_study":analysis["eligible_for_larger_precision_study"],
                      "analysis_path":str(directory/"analysis_summary.json")},indent=2))


if __name__=="__main__":
    main()
