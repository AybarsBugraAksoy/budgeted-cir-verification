#!/usr/bin/env python3
"""Independent raw-byte, arithmetic, ranking and gate audit of the probe.

Imports no primary precision preparation, scorer or analyzer implementation.
Float64 CPU reference arithmetic audits logged GPU values with fixed bounds;
it does not substitute a different GPU kernel or replace ranking scores.
"""
import argparse
import base64
from collections import Counter,defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
READOUTS=("full_bf16","two_row_bf16","two_row_fp32")
DEPTHS=(20,50)


def require(condition,message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def mean(values):
    return math.fsum(values)/len(values)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def close(a,b,name="number",tol=1e-11):
    require(not isinstance(a,bool) and isinstance(a,(int,float)) and math.isfinite(a),f"Invalid {name}")
    require(abs(a-b)<=tol,f"Mismatch {name}: {a} versus {b}")


def compare(actual,expected,name):
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and set(actual)==set(expected),f"Field set differs: {name}")
        for k,v in expected.items():
            compare(actual[k],v,name+"."+k)
    elif isinstance(expected,list):
        require(isinstance(actual,list) and len(actual)==len(expected),f"Length differs: {name}")
        for i,(a,b) in enumerate(zip(actual,expected)):
            compare(a,b,f"{name}[{i}]")
    elif isinstance(expected,bool) or expected is None or isinstance(expected,str):
        require(actual==expected,f"Value differs: {name}")
    else:
        close(actual,expected,name)


def decode_tensor(payload,shape):
    require(payload["dtype"]=="bfloat16" and payload["byteorder"]=="little" and payload["shape"]==shape,
            "BF16 payload profile differs")
    raw=base64.b64decode(payload["base64"],validate=True)
    require(len(raw)==math.prod(shape)*2 and hashlib.sha256(raw).hexdigest()==payload["sha256"],"Tensor bytes/shape/SHA differ")
    words=np.frombuffer(raw,dtype="<u2").astype(np.uint32)
    decoded=(words << 16).view(np.float32).reshape(shape)
    require(np.isfinite(decoded).all(),"Nonfinite actual state or weight")
    return decoded,raw


def checkpoint_rows(model_path,token_ids,width):
    model_path=Path(model_path)
    index=load(model_path/"model.safetensors.index.json")
    path=model_path/index["weight_map"]["lm_head.weight"]
    with path.open("rb") as stream:
        header_length=struct.unpack("<Q",stream.read(8))[0]
        require(0<header_length<100*1024*1024,"Invalid safetensors header length")
        header=json.loads(stream.read(header_length))
        spec=header["lm_head.weight"]
        require(spec["dtype"]=="BF16" and spec["shape"][1]==width,"Checkpoint head dtype/width mismatch")
        require(spec["data_offsets"][1]-spec["data_offsets"][0]==math.prod(spec["shape"])*2,"Checkpoint tensor offset mismatch")
        result=[]
        for token in token_ids:
            require(isinstance(token,int) and not isinstance(token,bool) and 0<=token<spec["shape"][0],"Token outside checkpoint vocabulary")
            stream.seek(8+header_length+spec["data_offsets"][0]+token*width*2)
            data=stream.read(width*2)
            require(len(data)==width*2,"Truncated checkpoint row")
            result.append(data)
    return b"".join(result)


def audit_dot(result,weights):
    shape=result["hidden_shape"]
    require(shape[:2]==[1,1] and shape[2]==weights.shape[1],"Paired final token shape mismatch")
    hidden,raw=decode_tensor(result["hidden_state"],shape)
    require(hashlib.sha256(raw).hexdigest()==result["hidden_sha256"],"Paired hidden identity differs")
    reference=weights.astype(np.float64) @ hidden.reshape(-1).astype(np.float64)
    errors={}
    for name in READOUTS:
        actual=result["readouts"][name]
        errors[name]=0.
        for label,target in zip(("true_logit","false_logit"),reference):
            value=actual[label]
            tolerance=2e-5*max(1.,abs(float(target)))
            if name!="two_row_fp32":
                magnitude=max(abs(float(target)),abs(value))
                tolerance+=2.**(math.floor(math.log2(magnitude))-7) if magnitude else 2.**-126
            error=abs(value-float(target))
            require(error<=tolerance,f"Recorded {name} logit outside fixed independent dot bound: {error}>{tolerance}")
            errors[name]=max(errors[name],error)
    return errors


def sigmoid(value):
    return 1/(1+math.exp(-value)) if value>=0 else math.exp(value)/(1+math.exp(value))


def is_BF16_grid(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        return False
    narrowed=np.asarray(value,dtype=np.float32)
    return float(narrowed)==value and (int(narrowed.view(np.uint32).item()) & 0xffff)==0


def metrics(ranking,positive,negative):
    positive=set(positive); negative=set(negative)
    require(positive and not positive&negative,"Known labels overlap or lack positives")
    seen=0; contributions=[]
    for i,cid in enumerate(ranking[:10],1):
        if cid in positive:
            seen+=1; contributions.append(seen/i)
    return {"ap10":math.fsum(contributions)/min(10,len(positive)),
            "explicit_negative_rate10":sum(cid in negative for cid in ranking[:10])/10,
            "unjudged_rate10":sum(cid not in positive|negative for cid in ranking[:10])/10}


def independently_analyze(queries,indexed):
    local={}; per_query=[]; historical=[]
    max_differences={f"{a}_minus_{b}":0. for a,b in itertools.combinations(READOUTS,2)}
    for q in sorted(queries,key=lambda q:q["query_id"]):
        ids=q["candidate_ids"]
        actual=[indexed[f"{q['query_id']}:{r:02d}"]["result"] for r in range(1,51)]
        margins={name:[r["readouts"][name]["true_logit"]-r["readouts"][name]["false_logit"] for r in actual] for name in READOUTS}
        supports={name:[sigmoid(v) for v in values] for name,values in margins.items()}
        for a,b in itertools.combinations(READOUTS,2):
            key=f"{a}_minus_{b}"
            max_differences[key]=max(max_differences[key],max(abs(x-y) for x,y in zip(margins[a],margins[b])))
        for k in DEPTHS:
            for name in READOUTS:
                order=sorted(range(k),key=lambda i:(-margins[name][i],i))
                ranks=[ids[i] for i in order]
                counts=Counter(margins[name][:k])
                entry={"query_id":q["query_id"],"component_id":q["component_id"],"depth":k,"readout":name,
                       "ranking":ranks,**metrics(ranks,q["positives"],q["negatives"]),
                       "unique_margin_levels":len(counts),"tied_candidate_pairs":sum(n*(n-1)//2 for n in counts.values()),
                       "boundary10_11_tied":margins[name][order[9]]==margins[name][order[10]],
                       "maximum_margin_tied":counts[max(counts)]>1,
                       "support_sort_ranking_differs":order!=sorted(range(k),key=lambda i:(-supports[name][i],i)),
                       "endpoint_support_count":sum(x in (0.,1.) for x in supports[name][:k])}
                per_query.append(entry); local[q["query_id"],k,name]=entry
            old=q["historical_original_scores"]
            historical.append({"query_id":q["query_id"],"component_id":q["component_id"],"depth":k,
                "fresh_full_bf16_max_abs_support_difference":max(abs(supports["full_bf16"][i]-old[i]) for i in range(k)),
                "ranking_differs_from_historical_cache":local[q["query_id"],k,"full_bf16"]["ranking"]!=[ids[i] for i in sorted(range(k),key=lambda i:(-old[i],i))],
                "scope":"Fresh-versus-historical numerical context only; not the paired precision effect."})
    summaries={}; components=[]
    for k in DEPTHS:
        summaries[str(k)]={}
        for name in READOUTS:
            entries=[local[q["query_id"],k,name] for q in sorted(queries,key=lambda q:q["query_id"])]
            grouped=defaultdict(list)
            for e in entries:
                grouped[e["component_id"]].append(e)
            minima=[]
            for cid,values in sorted(grouped.items()):
                minimum=min(v["ap10"] for v in values); minima.append(minimum)
                components.append({"component_id":cid,"depth":k,"readout":name,
                    "mean_ap10":mean([v["ap10"] for v in values]),"worst_wording_ap10":minimum,
                    "explicit_negative_rate10":mean([v["explicit_negative_rate10"] for v in values]),
                    "unjudged_rate10":mean([v["unjudged_rate10"] for v in values])})
            summaries[str(k)][name]={"mean_ap10":mean([v["ap10"] for v in entries]),"worst_wording_ap10":mean(minima),
                "explicit_negative_rate10":mean([v["explicit_negative_rate10"] for v in entries]),
                "unjudged_rate10":mean([v["unjudged_rate10"] for v in entries]),
                "tied_candidate_pairs":sum(v["tied_candidate_pairs"] for v in entries),
                "boundary10_11_tie_query_count":sum(v["boundary10_11_tied"] for v in entries),
                "maximum_margin_tie_query_count":sum(v["maximum_margin_tied"] for v in entries),
                "mean_unique_margin_levels":mean([v["unique_margin_levels"] for v in entries]),
                "support_sort_ranking_diff_query_count":sum(v["support_sort_ranking_differs"] for v in entries),
                "endpoint_support_count":sum(v["endpoint_support_count"] for v in entries)}
    comparisons={}
    for k in DEPTHS:
        comparisons[str(k)]={}
        for a,b in itertools.combinations(READOUTS,2):
            left=summaries[str(k)][a]; right=summaries[str(k)][b]
            pairs=[(local[q["query_id"],k,a],local[q["query_id"],k,b]) for q in sorted(queries,key=lambda q:q["query_id"])]
            comparisons[str(k)][f"{b}_minus_{a}"]={
                "mean_ap10_delta":right["mean_ap10"]-left["mean_ap10"],
                "worst_wording_ap10_delta":right["worst_wording_ap10"]-left["worst_wording_ap10"],
                "explicit_negative_rate10_delta":right["explicit_negative_rate10"]-left["explicit_negative_rate10"],
                "full_ranking_changed_query_count":sum(x["ranking"]!=y["ranking"] for x,y in pairs),
                "top10_ranking_changed_query_count":sum(x["ranking"][:10]!=y["ranking"][:10] for x,y in pairs),
                "ap_helped_query_count":sum(y["ap10"]>x["ap10"]+1e-12 for x,y in pairs),
                "ap_harmed_query_count":sum(y["ap10"]<x["ap10"]-1e-12 for x,y in pairs)}
    technical={"k50_fp32_tied_pairs_strictly_fewer_than_two_row_bf16":summaries["50"]["two_row_fp32"]["tied_candidate_pairs"]<summaries["50"]["two_row_bf16"]["tied_candidate_pairs"],
        "k50_fp32_full_ranking_differs_on_at_least_one_query":comparisons["50"]["two_row_fp32_minus_two_row_bf16"]["full_ranking_changed_query_count"]>=1}
    guards={}
    for k in DEPTHS:
        a=summaries[str(k)]["two_row_fp32"]; b=summaries[str(k)]["full_bf16"]
        guards[f"k{k}_mean_ap_not_lower_than_fresh_full_bf16"]=a["mean_ap10"]+1e-12>=b["mean_ap10"]
        guards[f"k{k}_observed_worst_wording_ap_not_lower"]=a["worst_wording_ap10"]+1e-12>=b["worst_wording_ap10"]
        guards[f"k{k}_explicit_negative_exposure_not_higher"]=a["explicit_negative_rate10"]<=b["explicit_negative_rate10"]+1e-12
    return summaries,comparisons,technical,guards,per_query,components,historical,max_differences


def audit(directory):
    from precision_probe_audit_contract import audit_contract
    directory=Path(directory)
    structural=audit_contract(directory,ROOT)
    protocol_path=directory/"protocol.json"
    require(sha(protocol_path)==protocol_path.with_suffix(".sha256").read_text().split()[0],"Protocol digest differs")
    protocol=load(protocol_path)
    for a in protocol["source_artifacts"]:
        require(sha(ROOT/a["path"])==a["sha256"],"Frozen source differs: "+a["path"])
    require(any(Path(a["path"]).name==Path(__file__).name for a in protocol["source_artifacts"]),"Auditor was not bound before inference")
    manifest=load(directory/"manifest.json"); inputs=rows(directory/"inputs.jsonl"); queries=rows(directory/"queries.jsonl")
    expected={r["judgment_id"]:r for r in inputs}
    require(len(inputs)==len(expected)==1800 and len(queries)==36,"Incomplete planned panel")
    source=rows(ROOT/"results/adaptive_depth/development_inputs.jsonl")
    ids=sorted({r["component_id"] for r in source},key=lambda c:(hashlib.sha256(f"precision-probe-components-v1:{c}".encode()).hexdigest(),c))[:6]
    require(set(ids)=={r["component_id"] for r in queries} and set(Counter(r["component_id"] for r in queries).values())=={6},"Outcome-independent whole-component selection differs")
    integrity=load(directory/"model_integrity.json")
    tokenizer=load(Path(integrity["model_path"])/"tokenizer.json")
    expected_ids={name:tokenizer["model"]["vocab"][name] for name in ("True","False")}
    require(expected_ids==load(directory/"analysis_plan.json")["answer_token_ids"],"Pinned tokenizer token mapping differs from plan")
    indexed={}; errors={name:0. for name in READOUTS}; profiles=set(); head_hashes=set()
    for shard in manifest["shards"]:
        cache=Path(shard["cache_path"]); records=rows(cache)
        require(len(records)==450 and {r["query_id"] for r in records}==set(shard["query_ids"]),"Incomplete physical shard")
        head=load(Path(str(cache)+".head_weights.json"))
        require(head["model_revision"]==protocol["model_revision"] and head["head_weights"]["bias"] is None,"Head profile changed")
        weights,raw=decode_tensor(head["head_weights"]["rows"],[2,3584])
        tokens=head["head_weights"]["label_token_ids"]
        require(tokens==expected_ids,"Actual readout token names differ from pinned tokenizer")
        require(raw==checkpoint_rows(integrity["model_path"],[tokens["True"],tokens["False"]],3584),"Actual selected head differs from pinned checkpoint")
        head_hashes.add(hashlib.sha256(raw).hexdigest())
        for r in records:
            identity=r["judgment_id"]
            require(identity in expected and identity not in indexed,"Duplicate/unplanned observation")
            require(all(r[k]==v for k,v in expected[identity].items()) and r["input_fingerprint"]==canonical_hash(expected[identity]),"Scored input differs")
            require(r["run_fingerprint"]==head["run_fingerprint"],"Head and observation profile differ")
            profiles.add(r["run_fingerprint"]); result=r["result"]
            require(result["weight_rows_sha256"]==head["head_weights"]["rows"]["sha256"] and result["label_token_ids"]==tokens,"State uses different answer rows")
            require(set(result["readouts"])==set(READOUTS),"Wrong readout set")
            for flag in ("same_hidden_state","tf32_disabled","fp32_autocast_disabled","head_bias_is_none"):
                require(result[flag] is True,"Paired invariant false")
            for field,value in {"full_vocab_dtype":"torch.bfloat16","hidden_dtype":"torch.bfloat16","row_bf16_dtype":"torch.bfloat16","row_fp32_dtype":"torch.float32"}.items():
                require(result[field]==value,"Numerical dtype changed")
            for name,value in result["readouts"].items():
                if name!="two_row_fp32":
                    require(is_BF16_grid(value["true_logit"]) and is_BF16_grid(value["false_logit"]),"Logged BF16 value is outside BF16 representable grid")
                close(value["margin"],value["true_logit"]-value["false_logit"],"logged margin")
                close(value["score"],sigmoid(value["margin"]),"logged support")
            residuals=audit_dot(result,weights)
            for name,value in residuals.items():
                errors[name]=max(errors[name],value)
            require(r["batch_stats"]["upstream_forward_count"]==1 and r["batch_stats"]["readout_count"]==3,"Physical forward count differs")
            indexed[identity]=r
    require(len(indexed)==1800 and len(profiles)==4 and len(head_hashes)==1,"Probe completeness/profile mismatch")
    summaries,comparisons,technical,guards,rankings,components,historical,differences=independently_analyze(queries,indexed)
    analysis_path=directory/"analysis_summary.json"; analysis=load(analysis_path)
    for field,value in {"summaries":summaries,"paired_comparisons":comparisons,"technical_gate":technical,"quality_guards":guards,
                        "maximum_absolute_margin_differences":differences}.items():
        compare(analysis[field],value,field)
    for filename,expected_rows in (("policy_rankings.jsonl",rankings),("component_metrics.jsonl",components),("historical_context.jsonl",historical)):
        compare(rows(directory/filename),expected_rows,filename)
    eligible=all(technical.values()) and all(guards.values())
    require(analysis["eligible_for_larger_precision_study"] is eligible,"Eligibility differs")
    require(analysis["protocol_sha256"]==sha(protocol_path) and analysis["new_quality_improvement_established"] is False,"Analysis scope/profile changed")
    for a in analysis["source_artifacts"]:
        require(sha(a["path"])==a["sha256"],"Analyzed cache changed")
    return {"status":"PASS","protocol_sha256":sha(protocol_path),"analysis_sha256":sha(analysis_path),
        "actual_final_states_and_checkpoint_rows_verified":True,"selected_FP32_dot_products_independently_checked":True,
        "all_rankings_quality_metrics_and_gate_reconstructed":True,"queries":36,"components":6,
        "new_physical_forward_evaluations":1800,"maximum_abs_CPU_float64_dot_residuals":errors,
        "CPU_reference_is_GPU_bit_exact_claim":False,"eligible_for_larger_precision_study":eligible,
        "independent_structure_and_runtime_profile":structural,
        "new_quality_or_efficiency_success_claimed":False,
        "scope":"Independent computation audit; point-quality development screen, not human semantic certification or untouched validation."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=ROOT/"results/precision_probe")
    args=parser.parse_args()
    result=audit(args.directory)
    (args.directory/"independent_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
