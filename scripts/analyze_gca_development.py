#!/usr/bin/env python3
"""Frozen full-development GCA analysis; no untouched-validation claim.

All comparative evidence must be actual, complete and origin-preserving. The
12 previously observed probe inputs remain identified, with a prespecified
204-input sensitivity. Parameters and progression gates are never fitted here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from grouped_setwise_admission import ABSTAIN, GCAPlan, LABELS, apply_evidence
from budgeted_cir import average_precision_at_k

POLICIES=("gca","original20","original44","original50","same_slot_pointwise44",
          "agreement_required","forward_only","reverse_only","rank_fusion")
SUMMARY_METRICS=("mean_ap10","worst_wording_ap10","explicit_negative_rate10","unjudged_rate10")
BOOTSTRAP_REPLICATES=10_000
NUMERIC_TOLERANCE=1e-12
COHORT_SEEDS={"all216":58620261123,"exclude_pilot204":58620261124}
EXPECTED_COHORTS={"all216":(216,36),"exclude_pilot204":(204,34)}
TIE="<tie>"


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path): return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
def mean(values): return math.fsum(values)/len(values)


def manual_ap(ranking,positives):
    if not positives or len(set(ranking))!=len(ranking):
        raise ValueError("Known-positive AP requires nonempty labels and a unique ranking")
    hits,total=0,0.
    for rank,cid in enumerate(ranking[:10],1):
        if cid in positives: hits+=1;total+=hits/rank
    value=total/min(10,len(positives))
    if abs(value-average_precision_at_k(ranking,positives,10))>1e-12:
        raise ValueError("Independent AP arithmetic differs from frozen AP")
    return value


def metrics(ranking,positives,negatives):
    if positives&negatives: raise ValueError("Public relevance sets overlap")
    return {"ap10":manual_ap(ranking,positives),
        "explicit_negative_rate10":sum(cid in negatives for cid in ranking[:10])/10,
        "unjudged_rate10":sum(cid not in positives and cid not in negatives for cid in ranking[:10])/10}


def public_label(cid,positive,negative):
    return "known_positive" if cid in positive else "explicit_negative" if cid in negative else "unjudged"


def exposure_changes(before,after,positive,negative):
    added=set(after[:10])-set(before[:10]);removed=set(before[:10])-set(after[:10])
    return {"known_positives_gained":len(added&positive),"known_positives_lost":len(removed&positive),
            "explicit_negatives_added":len(added&negative),"explicit_negatives_removed":len(removed&negative),
            "unjudged_added":len(added-positive-negative),"unjudged_removed":len(removed-positive-negative)}


def actual_controls(plan,cache,source):
    """Construct prespecified controls from real scores, never routing GCA."""
    ids,scores=cache["candidate_ids"],cache["original_scores"]
    if (len(ids)!=50 or len(set(ids))!=50 or len(scores)!=50 or ids!=source["candidate_ids"][:50]
            or list(plan.candidate_ids)!=ids[:44] or list(plan.anchor_scores)!=scores[:20]
            or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or not 0<=x<=1 for x in scores)):
        raise ValueError("Pointwise controls need exact real aligned50-candidate scores")
    same=list(plan.baseline_ranking)
    for g in plan.groups:
        winner=max(g.candidate_ids,key=lambda cid:(scores[ids.index(cid)],cid==g.incumbent_id,-ids.index(cid)))
        if winner!=g.incumbent_id:
            a,b=g.incumbent_slot-1,ids.index(winner);same[a],same[b]=same[b],same[a]
    point_order=sorted(range(44),key=lambda i:(-scores[i],i))
    point_rank={i:rank for rank,i in enumerate(point_order,1)}
    # Both inputs are ordinal ranks, each weight exactly one. No fitted k/weight.
    borda=sorted(range(44),key=lambda i:(i+1+point_rank[i],i))
    return {"original20":list(plan.baseline_ranking),
        "original44":[ids[i] for i in point_order],
        "original50":[ids[i] for i in sorted(range(50),key=lambda i:(-scores[i],i))],
        "same_slot_pointwise44":same,"rank_fusion":[ids[i] for i in borda]}


def canonical_argmax_set(record):
    logits=record["result"]["label_logits"]
    if set(logits)!=set(LABELS) or any(not math.isfinite(v) for v in logits.values()):
        raise ValueError("Need all actual ten finite logits")
    top=max(logits.values());winners=[k for k in LABELS if logits[k]==top]
    return sorted(ABSTAIN if label=="U" else record["candidate_label_map"][label] for label in winners)


def canonical_winner(record):
    choices=canonical_argmax_set(record)
    return choices[0] if len(choices)==1 else TIE


def ablation_ranking(plan,observations,mode):
    if mode not in ("agreement_required","forward_only","reverse_only"):
        raise ValueError("Unspecified controller ablation")
    ranking=list(plan.baseline_ranking);decisions=[]
    for g in plan.groups:
        orders=("forward","reverse") if mode=="agreement_required" else (mode.removesuffix("_only"),)
        records=[observations[g.group_id,order] for order in orders]
        choices=[canonical_winner(r) for r in records]
        selected=None
        if any(not r["result"]["format_guard_passed"] for r in records): reason="answer_format_guard"
        elif TIE in choices: reason="per_order_tie"
        elif len(set(choices))!=1: reason="order_disagreement"
        elif choices[0]==ABSTAIN: reason="abstain_choice"
        elif choices[0]==g.incumbent_id: reason="incumbent_choice"
        else:
            selected=choices[0]
            if selected not in g.challenger_ids: raise ValueError("Observed choice belongs to another group")
            reason="unique_agreed_challenger" if len(orders)==2 else "unique_single_order_challenger"
            a,b=g.incumbent_slot-1,plan.candidate_ids.index(selected)
            if ranking[a]!=g.incumbent_id or ranking[b]!=selected: raise ValueError("Ablation swap identity changed")
            ranking[a],ranking[b]=ranking[b],ranking[a]
        decisions.append({"group_id":g.group_id,"accepted":selected is not None,
                          "selected_candidate_id":selected,"reason":reason,"canonical_choices":choices})
    if set(ranking)!=set(plan.candidate_ids) or len(set(ranking))!=len(ranking):
        raise ValueError("Ablation lost a candidate identity")
    return {"ranking":ranking,"decisions":decisions}


def validate_units(metadata,expected_queries,expected_groups):
    if len(metadata)!=expected_queries or len({r["query_id"] for r in metadata})!=expected_queries:
        raise ValueError("Cohort query identities or counts changed")
    grouped=defaultdict(list)
    for r in metadata: grouped[r["component_id"]].append(r)
    if len(grouped)!=expected_groups or any(len(v)!=6 for v in grouped.values()):
        raise ValueError("Cohort must retain complete six-wording components")
    for field in ("intent_id","reference_group"):
        if len({r[field] for r in metadata})!=expected_groups or any(len({r[field] for r in v})!=1 for v in grouped.values()):
            raise ValueError("DEV components, reference groups and intent families must be one-to-one")
    return sorted(grouped)


def component_statistics(metric_rows,unit_ids):
    grouped=defaultdict(list)
    for r in metric_rows: grouped[r["policy"],r["component_id"]].append(r)
    if set(k[0] for k in grouped)!=set(POLICIES): raise ValueError("A prespecified policy is missing")
    values={};family_rows=[]
    for policy in POLICIES:
        values[policy]={m:[] for m in SUMMARY_METRICS}
        for unit in unit_ids:
            group=grouped[policy,unit]
            if len(group)!=6 or len({r["query_id"] for r in group})!=6: raise ValueError("Missing/repeated policy wordings")
            local={"mean_ap10":mean([r["ap10"] for r in group]),
                "worst_wording_ap10":min(r["ap10"] for r in group),
                "explicit_negative_rate10":mean([r["explicit_negative_rate10"] for r in group]),
                "unjudged_rate10":mean([r["unjudged_rate10"] for r in group])}
            for metric in SUMMARY_METRICS: values[policy][metric].append(local[metric])
            family_rows.append({"component_id":unit,"intent_id":group[0]["intent_id"],
                "reference_group":group[0]["reference_group"],"is_reused_pilot":group[0]["is_reused_pilot"],"policy":policy,**local})
    summaries={policy:{metric:mean(v) for metric,v in metrics_.items()} for policy,metrics_ in values.items()}
    return summaries,values,family_rows


def quantile(sorted_values,p):
    position=(len(sorted_values)-1)*p;lo=math.floor(position);hi=math.ceil(position)
    return sorted_values[lo]+(sorted_values[hi]-sorted_values[lo])*(position-lo)


def paired_contrasts(summaries,values,unit_ids,seed,replicates=BOOTSTRAP_REPLICATES):
    rng=random.Random(seed);g=len(unit_ids)
    draws=[[rng.randrange(g) for _ in range(g)] for _ in range(replicates)]
    contrasts={}
    for control in POLICIES:
        if control=="gca": continue
        contrast={}
        for metric in SUMMARY_METRICS:
            differences=[a-b for a,b in zip(values["gca"][metric],values[control][metric])]
            samples=sorted(math.fsum(differences[i] for i in draw)/g for draw in draws)
            contrast[metric]={"estimate":summaries["gca"][metric]-summaries[control][metric],
                "ci95":[quantile(samples,.025),quantile(samples,.975)]}
        contrasts["gca_minus_"+control]=contrast
    metadata={"replicates":replicates,"seed":seed,"sorted_component_ids":unit_ids,
        "draw_indices_sha256":hashlib.sha256(json.dumps(draws,separators=(",",":")).encode()).hexdigest(),
        "algorithm":"Python random.Random(seed); nested replicate-by-G rng.randrange(G); paired complete components",
        "quantile":"linear interpolation at (N-1)*p, p=.025,.975",
        "scope":"Nominal exploratory development intervals; no simultaneous coverage or untouched-validation claim"}
    return contrasts,metadata


def progression_gate(summaries,contrasts):
    a,b=summaries["all216"],summaries["exclude_pilot204"]
    diff=contrasts["all216"]["gca_minus_original50"]["mean_ap10"]
    sensitivity=b["gca"]["mean_ap10"]-b["original50"]["mean_ap10"]
    tol=NUMERIC_TOLERANCE
    conditions={"mean_gain_at_least_one_pp":diff["estimate"]+tol>=.01,
        "mean_ci_lower_positive":diff["ci95"][0]>tol,
        **{"mean_above_"+p:a["gca"]["mean_ap10"]-a[p]["mean_ap10"]>tol for p in ("original44","same_slot_pointwise44","rank_fusion")},
        "worst_at_least_original20":a["gca"]["worst_wording_ap10"]+tol>=a["original20"]["worst_wording_ap10"],
        "negatives_no_more_than_original20":a["gca"]["explicit_negative_rate10"]<=a["original20"]["explicit_negative_rate10"]+tol,
        "negatives_no_more_than_original50":a["gca"]["explicit_negative_rate10"]<=a["original50"]["explicit_negative_rate10"]+tol,
        "sensitivity_mean_above_original50":sensitivity>tol,
        "sensitivity_negatives_no_more_than_original20":b["gca"]["explicit_negative_rate10"]<=b["original20"]["explicit_negative_rate10"]+tol}
    return {"conditions":conditions,"all_passed":all(conditions.values()),
        "gate_values":{"all216_mean_delta_vs_original50":diff["estimate"],"all216_mean_delta_ci95":diff["ci95"],
            "sensitivity_mean_delta_vs_original50":sensitivity,
            "all216_gca_mean_ap10":a["gca"]["mean_ap10"],"all216_gca_worst_wording_ap10":a["gca"]["worst_wording_ap10"],
            "all216_gca_explicit_negative_rate10":a["gca"]["explicit_negative_rate10"],
            "sensitivity_gca_explicit_negative_rate10":b["gca"]["explicit_negative_rate10"]},
        "numeric_tolerance":tol,
        "scope":"Pre-new-inference conjunctive DEVELOPMENT progression gate only; point exposure/worst guards are not statistical noninferiority or formal safety"}


def csv_write(path,records):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)


def audit(directory):
    import gca_development_io as io
    manifest,records,origins,source_runs,runtime=io.validate_merged(directory)
    protocol_path=directory/"protocol.json";protocol=json.loads(protocol_path.read_text())
    if protocol_path.with_suffix(".sha256").read_text().split()[0]!=sha(protocol_path): raise ValueError("Protocol sidecar mismatch")
    bound={Path(r["path"]).resolve():r["sha256"] for r in protocol["source_artifacts"]}
    for path in (Path(__file__),ROOT/"research/gca_development_analysis_spec.md",ROOT/"tests/test_gca_development_analysis.py",ROOT/"results/breadth_development/rankings.jsonl",directory/"analysis_plan.json"):
        if bound.get(path.resolve())!=sha(path): raise ValueError("Development protocol must bind analyzer/spec/tests and actual control scores")
    analysis_plan=json.loads((directory/"analysis_plan.json").read_text())
    if (tuple(analysis_plan["policies"])!=POLICIES or tuple(analysis_plan["metrics"])!=SUMMARY_METRICS
            or analysis_plan["bootstrap"]["replicates"]!=BOOTSTRAP_REPLICATES
            or analysis_plan["advancement"]["numeric_tolerance"]!=NUMERIC_TOLERANCE
            or any(analysis_plan["cohorts"][c]["bootstrap_seed"]!=seed for c,seed in COHORT_SEEDS.items())):
        raise ValueError("Authoritative frozen analysis plan differs from analysis constants")
    if any(p["config"]!=analysis_plan["main_method"]["config"] for p in manifest["queries"]):
        raise ValueError("Main method settings differ from authoritative analysis plan")
    pilot=json.loads((ROOT/"results/gca_smoke/manifest.json").read_text())
    reused=set(manifest["reused_pilot_query_ids"])
    if reused!=set(pilot["query_ids"]) or len(reused)!=12: raise ValueError("Pilot reuse set changed")
    keys={(r["query_id"],r["group_id"],r["order"]) for r in records}
    if len(records)!=1296 or len(keys)!=1296 or len({r["query_id"] for r in records})!=216:
        raise ValueError("Require all216 inputs and1296 genuine contexts")
    if sum(r["query_id"] in reused for r in records)!=72: raise ValueError("Exactly72 observations must be reused")
    return manifest,records,origins,source_runs,runtime,reused,sha(protocol_path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=ROOT/"results/gca_development")
    parser.add_argument("--report",type=Path,default=ROOT/"research/gca_development_results.md")
    args=parser.parse_args();directory=args.directory.resolve()
    manifest,records,origins,source_runs,runtime,reused,protocol_digest=audit(directory)
    public={r["query_id"]:r for r in rows(ROOT/"results/breadth_development/coverage/top100_manifest.jsonl")}
    pointwise={r["query_id"]:r for r in rows(ROOT/"results/breadth_development/rankings.jsonl")}
    observations={(r["query_id"],r["group_id"],r["order"]):r for r in records}
    metric_rows,group_rows,query_results,metadata=[],[],[],[]
    reason_counts=Counter();admissions_by_slot=Counter();order_agree=0;admitted_disagree=0
    deltas=[];accepted_utilities=[]
    for source in manifest["queries"]:
        plan=GCAPlan.from_mapping(source);q=public[plan.query_id]
        if q["split"]!="development": raise ValueError("Only originaldevelopment inputs allowed")
        for field in ("intent_id","reference_group","reference_signature","reference_image","instruction","positives","negatives","component_id"):
            if source.get(field)!=q[field]: raise ValueError(f"Manifest metadata or labels changed: {field}")
        info={"query_id":plan.query_id,"intent_id":q["intent_id"],"component_id":q["component_id"],
              "reference_group":q["reference_group"],"is_reused_pilot":plan.query_id in reused}
        metadata.append(info)
        local_obs={(g.group_id,o):observations[plan.query_id,g.group_id,o] for g in plan.groups for o in ("forward","reverse")}
        evidence={}
        for g in plan.groups:
            ev=[]
            for order in ("forward","reverse"):
                r=local_obs[g.group_id,order]
                ev.append({**{k:v for k,v in r.items() if k not in ("result","run_fingerprint","input_fingerprint","batch_stats")},
                           **{k:r["result"][k] for k in ("label_logits","label_mass","greedy_is_allowed")}})
            evidence[g.group_id]={"query_id":plan.query_id,"group_id":g.group_id,"observations":ev}
        result=apply_evidence(plan,evidence)
        if not result["evidence_complete"] or result["setwise_contexts_observed"]!=6: raise ValueError("Incomplete model evidence")
        ablations={mode:ablation_ranking(plan,local_obs,mode) for mode in ("agreement_required","forward_only","reverse_only")}
        rankings={"gca":result["ranking"],**actual_controls(plan,pointwise[plan.query_id],q),
                  **{k:v["ranking"] for k,v in ablations.items()}}
        if set(rankings)!=set(POLICIES): raise ValueError("Prespecified policy missing")
        positive,negative=set(q["positives"]),set(q["negatives"]);local={}
        for policy in POLICIES:
            local[policy]=metrics(rankings[policy],positive,negative)
            metric_rows.append({**info,"policy":policy,**local[policy]})
        delta=local["gca"]["ap10"]-local["original20"]["ap10"];deltas.append(delta)
        for decision,g in zip(result["decisions"],plan.groups):
            argmax_sets=[canonical_argmax_set(local_obs[g.group_id,o]) for o in ("forward","reverse")]
            choices=[canonical_winner(local_obs[g.group_id,o]) for o in ("forward","reverse")]
            agree=argmax_sets[0]==argmax_sets[1];order_agree+=int(agree);admitted_disagree+=int(decision["accepted"] and not agree)
            reason_counts[decision["reason"]]+=1
            winner=decision["selected_candidate_id"];isolated=None
            if winner is not None:
                trial=list(plan.baseline_ranking);a,b=g.incumbent_slot-1,plan.candidate_ids.index(winner);trial[a],trial[b]=trial[b],trial[a]
                isolated=manual_ap(trial,positive)-local["original20"]["ap10"]
                accepted_utilities.append(isolated);admissions_by_slot[g.incumbent_slot]+=1
            group_rows.append({**info,"group_id":g.group_id,"incumbent_id":g.incumbent_id,"incumbent_slot":g.incumbent_slot,
                "accepted":decision["accepted"],"selected_candidate_id":winner,"reason":decision["reason"],
                "score_margin":decision.get("score_margin"),"pooled_choice_scores":json.dumps(decision["pooled_choice_scores"],sort_keys=True),
                "forward_canonical_winner":choices[0],"reverse_canonical_winner":choices[1],"order_agrees":agree,
                "forward_argmax_sets":json.dumps(argmax_sets[0]),"reverse_argmax_sets":json.dumps(argmax_sets[1]),
                "canonical_argmax_sets_agree":agree,
                "forward_format_guard":local_obs[g.group_id,"forward"]["result"]["format_guard_passed"],
                "reverse_format_guard":local_obs[g.group_id,"reverse"]["result"]["format_guard_passed"],
                "selected_public_label":public_label(winner,positive,negative) if winner else "no_admission",
                "incumbent_public_label":public_label(g.incumbent_id,positive,negative),"isolated_known_ap10_delta_if_swapped":isolated,
                **{mode+"_selected_candidate_id":ablations[mode]["decisions"][int(g.group_id[1:])]["selected_candidate_id"] for mode in ablations}})
        changes={policy:exposure_changes(rankings["original20"],ranking,positive,negative) for policy,ranking in rankings.items()}
        query_results.append({**result,**info,"gca_minus_original20_ap10":delta,"policy_rankings":rankings,
            "exposure_changes_vs_original20":changes,"ablation_decisions":{k:v["decisions"] for k,v in ablations.items()}})
    summaries,contrasts,bootstrap,cohort_counts,family_rows={},{},{},{},[]
    for cohort,seed in COHORT_SEEDS.items():
        selected=metadata if cohort=="all216" else [r for r in metadata if not r["is_reused_pilot"]]
        n,g=EXPECTED_COHORTS[cohort];units=validate_units(selected,n,g)
        selected_ids={r["query_id"] for r in selected}
        cohort_rows=[r for r in metric_rows if r["query_id"] in selected_ids]
        summaries[cohort],values,families=component_statistics(cohort_rows,units)
        contrasts[cohort],bootstrap[cohort]=paired_contrasts(summaries[cohort],values,units,seed)
        family_rows.extend({"cohort":cohort,**r} for r in families)
        cohort_counts[cohort]={"queries":n,"components":g,"families":g,"wordings_per_family":6}
    gate=progression_gate(summaries,contrasts)
    costs={"gca":{"ranking_prompts":26,"image_presentations":100},
        "agreement_required":{"ranking_prompts":26,"image_presentations":100},
        "forward_only":{"ranking_prompts":23,"image_presentations":70},"reverse_only":{"ranking_prompts":23,"image_presentations":70},
        "original20":{"ranking_prompts":20,"image_presentations":40},"original50":{"ranking_prompts":50,"image_presentations":100},
        **{p:{"ranking_prompts":44,"image_presentations":88} for p in ("original44","same_slot_pointwise44","rank_fusion")}}
    actual_tokens={}
    for name,predicate in (("reused",lambda r:r["query_id"] in reused),("new",lambda r:r["query_id"] not in reused),("total",lambda r:True)):
        selected=[r for r in records if predicate(r)]
        actual_tokens[name]={"setwise_prompts":len(selected),"image_presentations":10*len(selected),
            "input_tokens":sum(r["result"]["input_tokens"] for r in selected),
            "visual_tokens":sum(r["result"]["visual_tokens"] for r in selected),
            "max_input_tokens":max(r["result"]["input_tokens"] for r in selected)}
    masses=[r["result"]["label_mass"] for r in records]
    for scope,tally in actual_tokens.items():
        for runtime_field,record_field in (("contexts","setwise_prompts"),("image_presentations","image_presentations"),("input_tokens","input_tokens"),("visual_tokens","visual_tokens")):
            if runtime[scope][runtime_field]!=tally[record_field]:
                raise ValueError("Source runtime aggregates differ from actual merged support/token counts")
    result={"study":"FROZEN_GCA_FULL_DEVELOPMENT_DIAGNOSTIC","execution_integrity_passed":True,
        "population_accuracy_success_declared":False,"untouched_validation":False,"cohort_counts":cohort_counts,
        "query_count":216,"component_count":36,"family_count":36,"summaries":summaries,"contrasts":contrasts,
        "bootstrap":bootstrap,"progression_gate":gate,"advancement_gate_passed":gate["all_passed"],
        "main_controller_unchanged":True,"model_thresholds_or_routes_tuned_on_this_collection":False,
        "actual_reused_setwise_prompts":72,"actual_new_setwise_prompts":1224,"actual_total_setwise_prompts":1296,
        "actual_reused_image_presentations":720,"actual_new_image_presentations":12240,"actual_total_image_presentations":12960,
        "cached_real_original20_scores_reused":4320,"logical_ranking_prompts_whole_panel":5616,"logical_image_presentations_whole_panel":21600,
        "actual_support_and_token_accounting":actual_tokens,"source_runtime_accounting":runtime,"source_runs":source_runs,
        "logical_per_query_costs":costs,"admission_reason_counts":dict(reason_counts),
        "accepted_replacements":sum(r["accepted_count"] for r in query_results),"admissions_by_slot":dict(admissions_by_slot),
        "all_unchanged_inputs":sum(r["accepted_count"]==0 for r in query_results),
        "canonical_argmax_set_agreement":{"consistent":order_agree,"total":648,"definition":"Exact identity-mapped argmax sets, including U; distinct ties are not agreement"},
        "accepted_despite_order_disagreement":admitted_disagree,
        "known_ap_inputs_helped":sum(d>0 for d in deltas),"known_ap_inputs_harmed":sum(d<0 for d in deltas),"known_ap_inputs_unchanged":sum(d==0 for d in deltas),
        "gca_top10_changes_vs_original20":{k:sum(r["exposure_changes_vs_original20"]["gca"][k] for r in query_results)
            for k in ("known_positives_gained","known_positives_lost","explicit_negatives_added","explicit_negatives_removed","unjudged_added","unjudged_removed")},
        "accepted_isolated_known_ap_helpful":sum(d>0 for d in accepted_utilities),
        "accepted_isolated_known_ap_harmful":sum(d<0 for d in accepted_utilities),"accepted_isolated_known_ap_neutral":sum(d==0 for d in accepted_utilities),
        "answer_label_mass":{"minimum":min(masses),"mean":mean(masses),"maximum":max(masses),
            "format_guard_failures":sum(not r["result"]["format_guard_passed"] for r in records),
            "outside_global_greedy_tokens":sum(not r["result"]["greedy_is_allowed"] for r in records)},
        "protocol_sha256":protocol_digest,"merged_cache_sha256":sha(directory/"setwise_scores.jsonl"),
        "origin_sidecar_sha256":sha(directory/"origin_sidecar.jsonl"),"analysis_script_sha256":sha(Path(__file__)),
        "analysis_plan_sha256":sha(directory/"analysis_plan.json"),
        "scope":"Observed DEVELOPMENT data only. Full216 includes12 previously observed pilot inputs;204 sensitivity is still design data. Nominal paired component bootstrap intervals do not restore untouched status or provide simultaneous inference, calibrated relevance risk or statistical safety. Unjudged is not negative. Costs count images, not FLOP equivalence."}
    csv_write(directory/"per_query_policy_metrics.csv",metric_rows);csv_write(directory/"per_family_policy_metrics.csv",family_rows)
    csv_write(directory/"group_decisions.csv",group_rows)
    (directory/"controller_results.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in query_results))
    (directory/"analysis_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    report=["# Full GCA development diagnostic","",
        "**Observed development evidence only. This is not untouched validation or a population-success claim.**","",
        "The unchanged GCA controller and prompt used all216 development inputs in36 complete six-wording families/components. The exact72 prior probe observations were reused;1,224 new ten-image contexts were collected on204 remaining inputs. All1,296 real observations are origin-preserving and passed strict source/journal/support/image/budget checks.",""]
    for cohort in COHORT_SEEDS:
        report += ["## "+cohort,"","| Policy | Mean AP@10 | Observed worst-wording AP@10 | Explicit negatives@10 | Unjudged@10 |","|---|---:|---:|---:|---:|"]
        for policy in POLICIES:
            report.append("| "+policy+" | "+" | ".join(f"{100*summaries[cohort][policy][m]:.3f}%" for m in SUMMARY_METRICS)+" |")
        report += ["","| GCA minus control | Mean AP delta, nominal95% interval | Worst-wording delta, nominal95% interval |","|---|---:|---:|"]
        for control in POLICIES:
            if control=="gca": continue
            c=contrasts[cohort]["gca_minus_"+control]
            text=lambda metric:f"{100*c[metric]['estimate']:+.3f} pp [{100*c[metric]['ci95'][0]:+.3f}, {100*c[metric]['ci95'][1]:+.3f}]"
            report.append(f"| {control} | {text('mean_ap10')} | {text('worst_wording_ap10')} |")
        report += ["","Exposure contrasts and all nominal paired intervals are in the machine-readable summary. All wordings stay together in the10,000 component-bootstrap replicates. These exploratory intervals are unadjusted across comparisons.",""]
    report += ["## Prespecified progression decision","",f"**Development advancement gate: {'PASS' if gate['all_passed'] else 'FAIL'}.** All conditions were fixed before the new observations.",""]
    report += [f"- {name}: {'PASS' if passed else 'FAIL'}" for name,passed in gate["conditions"].items()]
    report += ["",("The development gate permits considering a separately frozen independent external evaluation; it establishes no generalization result." if gate["all_passed"] else "Do not advance unchanged GCA to new external validation. Preserve this failure and decide separate future work from the recorded findings; do not silently replace the main method with its best ablation."),"",
        "The point checks on worst-wording AP and explicit negatives are practical screening choices, not formal noninferiority or risk bounds.","",
        "## Behavior and costs","",f"GCA admitted {result['accepted_replacements']} replacements; {result['all_unchanged_inputs']} inputs retained every original anchor. Known-positive AP improved on {result['known_ap_inputs_helped']} inputs and decreased on {result['known_ap_inputs_harmed']}. Exact canonical argmax sets agreed in {order_agree}/648 groups; {admitted_disagree} admissions occurred despite disagreement. Different tied sets do not count as agreement. Isolated known-AP effects are retrospective and nonadditive. Unjudged candidates are not certified negatives.","",
        "Physical new collection: 1,224 prompts and 12,240 image presentations. Reused probe: 72 prompts/720 presentations. Full logical method: 4,320 cached original20 judgments plus 1,296 setwise contexts, giving 5,616 ranking prompts and 21,600 image presentations. Per-query GCA/agreement costs 26/100; single-order diagnostics 23/70; Original44/same-slot/Borda 44/88; Original50 50/100. These are image/prompt counts, not compute equivalences. Actual per-origin token, GPU-forward, preprocessing, process-wall and memory accounting is retained in the summary; cached pointwise runtime and full deployment latency are outside the new collection ledger.","",
        "The204-input sensitivity removes direct probe reuse but remains observed development data. No96-input supplement or129 old held-out family is used to tune this collection. All old outcomes remain observed; genuinely independent validation is still required for any later generalization claim.","",
        "Evidence: [summary](../results/gca_development/analysis_summary.json), [group decisions](../results/gca_development/group_decisions.csv), [per-query metrics](../results/gca_development/per_query_policy_metrics.csv), [exact policy rankings](../results/gca_development/controller_results.jsonl).",""]
    args.report.write_text("\n".join(report));print(json.dumps(result,indent=2))


if __name__=="__main__": main()
