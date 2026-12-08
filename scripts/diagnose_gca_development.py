#!/usr/bin/env python3
"""Bounded POSTHOC rank diagnostics after the frozen GCA development failure.

No neural inference, invented comparison, threshold fit, population interval or
replacement of the prespecified result/gate. Replays only suppress an already
recorded admission; the label oracle is an impossible planning bound.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import itertools
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/"results/gca_development"
SLOTS=(1,5,10)
TOL=1e-12


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path): return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
def mean(values): return sum(values)/len(values)


def ap(ranking,positive):
    if not positive or len(ranking)!=len(set(ranking)): raise ValueError("Invalid AP ranking/denominator")
    hits,total=0,0.
    for rank,cid in enumerate(ranking[:10],1):
        if cid in positive: hits+=1;total+=hits/rank
    return total/min(10,len(positive))


def metrics(ranking,positive,negative):
    if positive&negative: raise ValueError("Public label overlap")
    return {"ap10":ap(ranking,positive),"explicit_negative_rate10":sum(x in negative for x in ranking[:10])/10,
            "unjudged_rate10":sum(x not in positive and x not in negative for x in ranking[:10])/10}


def classify(cid,positive,negative):
    return "known_positive" if cid in positive else "explicit_negative" if cid in negative else "unjudged"


def swap(ranking,incumbent,winner,slot,tail_ids):
    i,j=slot-1,tail_ids.index(winner)
    if ranking[i]!=incumbent or ranking[j]!=winner: raise ValueError("Swap would displace another identity")
    ranking[i],ranking[j]=ranking[j],ranking[i]


def summarize(records,policies):
    grouped=defaultdict(list)
    for row in records: grouped[row["intent_id"]].append(row)
    if any(len(v)!=6 for v in grouped.values()): raise ValueError("Keep complete six-wording families")
    result={}
    for policy in policies:
        result[policy]={"mean_ap10":mean([mean([r[policy]["ap10"] for r in group]) for group in grouped.values()]),
            "worst_wording_ap10":mean([min(r[policy]["ap10"] for r in group) for group in grouped.values()]),
            "explicit_negative_rate10":mean([mean([r[policy]["explicit_negative_rate10"] for r in group]) for group in grouped.values()]),
            "unjudged_rate10":mean([mean([r[policy]["unjudged_rate10"] for r in group]) for group in grouped.values()])}
    return result


def slot_statistics(records,slot):
    selected=[r["slot_records"][str(slot)] for r in records if r["slot_records"][str(slot)]["accepted"]]
    isolated=[r["isolated_known_ap10_delta"] for r in selected]
    contextual=[r["gca"]["ap10"]-r[f"keep{slot}"]["ap10"] for r in records]
    transitions=Counter(r["incumbent_label"]+" -> "+r["selected_label"] for r in selected)
    return {"inputs":len(records),"admissions":len(selected),"retentions":len(records)-len(selected),
        "isolated_known_ap_helpful":sum(d>TOL for d in isolated),"isolated_known_ap_harmful":sum(d < -TOL for d in isolated),
        "isolated_known_ap_neutral":sum(abs(d)<=TOL for d in isolated),
        "isolated_known_ap_delta_sum":sum(isolated),"isolated_known_ap_delta_per_input":sum(isolated)/len(records),
        "known_positive_appearances_gained":sum(r["selected_label"]=="known_positive" for r in selected),
        "known_positive_appearances_lost":sum(r["incumbent_label"]=="known_positive" for r in selected),
        "explicit_negative_appearances_added":sum(r["selected_label"]=="explicit_negative" for r in selected),
        "explicit_negative_appearances_removed":sum(r["incumbent_label"]=="explicit_negative" for r in selected),
        "unjudged_appearances_added":sum(r["selected_label"]=="unjudged" for r in selected),
        "unjudged_appearances_removed":sum(r["incumbent_label"]=="unjudged" for r in selected),
        "public_label_transitions":dict(transitions),
        "main_minus_suppress_slot_mean_ap10":mean(contextual),
        "main_better_than_suppress_inputs":sum(d>TOL for d in contextual),
        "main_worse_than_suppress_inputs":sum(d < -TOL for d in contextual),
        "main_equal_to_suppress_inputs":sum(abs(d)<=TOL for d in contextual)}


def main():
    files=[DIRECTORY/name for name in ("analysis_summary.json","controller_results.jsonl","group_decisions.csv", "per_query_policy_metrics.csv","manifest.json","analysis_plan.json","protocol.json")]
    public_path=ROOT/"results/breadth_development/coverage/top100_manifest.jsonl"
    pointwise_path=ROOT/"results/breadth_development/rankings.jsonl"
    summary=json.loads(files[0].read_text())
    if summary["query_count"]!=216 or summary["advancement_gate_passed"] is not False or not summary["execution_integrity_passed"]:
        raise ValueError("This bounded diagnosis is defined after the complete negative fullDEV result")
    if sha(DIRECTORY/"protocol.json")!=summary["protocol_sha256"]: raise ValueError("Frozen protocol changed")
    protocol=json.loads((DIRECTORY/"protocol.json").read_text())
    for artifact in protocol["source_artifacts"]:
        path=Path(artifact["path"]);path=path if path.is_absolute() else ROOT/path
        if sha(path)!=artifact["sha256"]: raise ValueError("A frozen study source changed")
    original={r["query_id"]:r for r in rows(public_path)}
    cached={r["query_id"]:r for r in rows(pointwise_path)}
    controllers={r["query_id"]:r for r in rows(DIRECTORY/"controller_results.jsonl")}
    manifest=json.loads((DIRECTORY/"manifest.json").read_text());plans={r["query_id"]:r for r in manifest["queries"]}
    csv_decisions=list(csv.DictReader((DIRECTORY/"group_decisions.csv").open()))
    decisions={(r["query_id"],int(r["incumbent_slot"])):r for r in csv_decisions}
    metric_csv=list(csv.DictReader((DIRECTORY/"per_query_policy_metrics.csv").open()))
    known_metrics={(r["query_id"],r["policy"]):r for r in metric_csv}
    if (len(controllers)!=216 or set(controllers)!=set(original) or set(plans)!=set(original)
            or len(csv_decisions)!=648 or len(decisions)!=648 or len(metric_csv)!=216*9):
        raise ValueError("Incomplete originalDEV source/metrics/decision coverage")
    result_rows=[]
    for qid in sorted(controllers):
        trace=controllers[qid];q=original[qid];plan=plans[qid]
        if q["split"]!="development" or q["intent_id"]!=trace["intent_id"]: raise ValueError("Only exact originalDEV data allowed")
        ids,score=cached[qid]["candidate_ids"],cached[qid]["original_scores"]
        if ids!=q["candidate_ids"][:50] or plan["candidate_ids"]!=ids[:44] or plan["anchor_scores"]!=score[:20]:
            raise ValueError("Cached pointwise/planned candidates changed")
        baseline=[ids[i] for i in sorted(range(20),key=lambda i:(-score[i],i))]+ids[20:44]
        if baseline!=trace["baseline_ranking"] or baseline!=trace["policy_rankings"]["original20"]:
            raise ValueError("Actual baseline ranking changed")
        positive,negative=set(q["positives"]),set(q["negatives"])
        replay={"gca":baseline.copy(),**{f"keep{s}":baseline.copy() for s in SLOTS}}
        slot_records={}
        for d,g in zip(trace["decisions"],plan["groups"]):
            slot=int(d["incumbent_slot"]);csvrow=decisions[qid,slot]
            if (slot not in SLOTS or d["incumbent_id"]!=g["incumbent_id"]
                    or d["accepted"]!=(csvrow["accepted"]=="True")
                    or (d["selected_candidate_id"] or "")!=csvrow["selected_candidate_id"]):
                raise ValueError("CSV and actual controller decisions differ")
            isolated=0.;winner=d["selected_candidate_id"]
            if d["accepted"]:
                if winner not in g["challenger_ids"]: raise ValueError("Winner not in exactgroup")
                trial=baseline.copy();swap(trial,d["incumbent_id"],winner,slot,ids)
                isolated=ap(trial,positive)-ap(baseline,positive)
                if abs(isolated-float(csvrow["isolated_known_ap10_delta_if_swapped"]))>TOL:
                    raise ValueError("Stored isolated knownAP utility differs")
                for policy,ranking in replay.items():
                    if policy!=f"keep{slot}": swap(ranking,d["incumbent_id"],winner,slot,ids)
            slot_records[str(slot)]={"accepted":d["accepted"],"incumbent_id":d["incumbent_id"],"selected_candidate_id":winner,
                "incumbent_label":classify(d["incumbent_id"],positive,negative),
                "selected_label":classify(winner,positive,negative) if winner else "no_admission",
                "isolated_known_ap10_delta":isolated}
        if replay["gca"]!=trace["ranking"]: raise ValueError("Actual exactswap main ranking differs")
        original50=[ids[i] for i in sorted(range(50),key=lambda i:(-score[i],i))]
        local={"original20":metrics(baseline,positive,negative),"original50":metrics(original50,positive,negative),
               **{policy:metrics(ranking,positive,negative) for policy,ranking in replay.items()}}
        for policy in ("gca","original20","original50"):
            for metric,value in local[policy].items():
                if abs(value-float(known_metrics[qid,policy][metric]))>TOL: raise ValueError("Reconstructed actual metric differs")
        # Exactly 9² choices: retain or one originalgroup challenger for slots5/10.
        # Slot1 remains baseline. Public labels choose actions only in this oracle.
        bound=ap(baseline,positive);best_ranking=baseline.copy();best_actions=[];best_key=(bound,0)
        remaining=[g for g in plan["groups"] if int(g["incumbent_slot"])!=1]
        if [int(g["incumbent_slot"]) for g in remaining]!=[5,10]: raise ValueError("Fixed oracle route changed")
        for choices in itertools.product(*[[None]+g["challenger_ids"] for g in remaining]):
            ranking=baseline.copy();actions=[]
            for g,winner in zip(remaining,choices):
                if winner is not None:
                    swap(ranking,g["incumbent_id"],winner,int(g["incumbent_slot"]),ids)
                    actions.append({"slot":g["incumbent_slot"],"candidate_id":winner})
            value=ap(ranking,positive);key=(value,-len(actions))
            if key>best_key: bound=value;best_ranking=ranking;best_actions=actions;best_key=key
        if bound+TOL<local["keep1"]["ap10"] or bound+TOL<local["original20"]["ap10"]:
            raise ValueError("Restricted oracle must dominate allowedactual replay/baseline")
        analytical=baseline.copy()
        for g in remaining:
            if g["incumbent_id"] not in positive:
                available=next((cid for cid in g["challenger_ids"] if cid in positive),None)
                if available is not None: swap(analytical,g["incumbent_id"],available,int(g["incumbent_slot"]),ids)
        if abs(ap(analytical,positive)-bound)>TOL:
            raise ValueError("Independent binary-AP monotonicity and81-choice enumeration disagree")
        local["slot1_disabled_label_oracle"]=metrics(best_ranking,positive,negative)
        result_rows.append({"query_id":qid,"intent_id":q["intent_id"],"component_id":q["component_id"],
            "is_reused_pilot":trace["is_reused_pilot"],"slot_records":slot_records,
            "restricted_oracle_actions":best_actions,**local})
    policies=("original20","original50","gca","keep1","keep5","keep10","slot1_disabled_label_oracle")
    cohorts={}
    for name,chosen,expected in (("all216",result_rows,(216,36)),("exclude_pilot204",[r for r in result_rows if not r["is_reused_pilot"]],(204,34))):
        if (len(chosen),len({r["intent_id"] for r in chosen}))!=expected: raise ValueError("Diagnostic cohort counts changed")
        stats=summarize(chosen,policies)
        for policy in ("original20","original50","gca"):
            for metric,value in stats[policy].items():
                if abs(value-summary["summaries"][name][policy][metric])>TOL: raise ValueError("Actual source summary differs")
        cohorts[name]={"query_count":len(chosen),"family_count":expected[1],"summaries":stats,
            "slot_statistics":{str(slot):slot_statistics(chosen,slot) for slot in SLOTS},
            "replay_mean_ap_deltas":{policy:{"minus_original20":stats[policy]["mean_ap10"]-stats["original20"]["mean_ap10"],
                "minus_gca":stats[policy]["mean_ap10"]-stats["gca"]["mean_ap10"],
                "minus_original50":stats[policy]["mean_ap10"]-stats["original50"]["mean_ap10"]} for policy in ("keep1","keep5","keep10","slot1_disabled_label_oracle")}}
    sources=[{"path":str(path),"sha256":sha(path)} for path in files+[public_path,pointwise_path,Path(__file__).resolve()]]
    result={"study":"POSTHOC_GCA_RANK_DIAGNOSIS_AFTER_NEGATIVE_DEVELOPMENT_RESULT",
        "generated_utc":datetime.now(timezone.utc).isoformat(),"posthoc_after_outcome_access":True,
        "main_gca_advancement_gate_passed":False,"main_result_and_gate_preserved":True,
        "new_neural_inference":False,"synthetic_comparison_evidence":False,
        "population_intervals_computed":False,"new_method_validated":False,"uses_supplemental_or_heldout_inputs":False,
        "cohorts":cohorts,"restricted_oracle_choices_per_query":81,
        "restricted_oracle_independent_monotonicity_check_passed":True,"source_artifacts":sources,"per_query":result_rows,
        "scope":"ObservedDEV-only bounded posthoc description. Suppression replays reuse actualother admissions unchanged; they are not new comparisons or a validatedmethod. Labeloracle uses unavailable publicanswers; unjudged remains unjudged. Oracle negative/unjudged exposure is only one deterministic AP-optimal tie-resolved ranking, not an exposure optimum. No thresholds tuned, no CI, no replacementofprespecifiedmainresult/gate. Isolated swaputilities are nonadditive; main-minus-suppression is a separate whole-ranking contextual difference."}
    path=DIRECTORY/"posthoc_rank_diagnostics.json";path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    allstats=cohorts["all216"];s=allstats["summaries"]
    text=["# Posthoc diagnosis of the failed GCA development result","",
        "**Computed after viewing the negative216-input result. Development-only diagnosis; no new neural inference, comparison evidence, confidence interval, threshold tuning or validated replacement method. The frozen main result and failed advancement gate remain unchanged.**","",
        "GCA added77 known-positive top-ten appearances and removed59, yet its mean AP was slightly below Original20. Appearance counts ignore where positives occur. The following fixed slot diagnostics separate early-rank losses from later gains; isolated swap effects are not additive.","",
        "| Slot | Admissions | Isolated known-AP helpful / harmful / neutral | Known positives gained / lost | Explicit negatives added / removed | Isolated AP change per216 inputs |","|---|---:|---:|---:|---:|---:|"]
    for slot,v in allstats["slot_statistics"].items():
        text.append(f"| {slot} | {v['admissions']} | {v['isolated_known_ap_helpful']} / {v['isolated_known_ap_harmful']} / {v['isolated_known_ap_neutral']} | {v['known_positive_appearances_gained']} / {v['known_positive_appearances_lost']} | {v['explicit_negative_appearances_added']} / {v['explicit_negative_appearances_removed']} | {100*v['isolated_known_ap_delta_per_input']:+.3f} pp |")
    text += ["","Rank1 admissions lost more known-positive appearances than they gained, while ranks5/10 gained more than they lost. AP rewards early relevant results more strongly: net positive counts across the whole top ten can therefore rise while AP falls. Holding rank1 fixed in the complete recorded action set raises mean AP by0.660 percentage points; this is a posthoc output-level diagnostic, not proof of an error mechanism or improvement on new data."]
    text += ["","| Descriptive replay / bound | Mean AP@10 | Observed worst-wording AP@10 | Explicit negatives@10 |","|---|---:|---:|---:|"]
    for policy in policies:
        text.append(f"| {policy} | {100*s[policy]['mean_ap10']:.3f}% | {100*s[policy]['worst_wording_ap10']:.3f}% | {100*s[policy]['explicit_negative_rate10']:.3f}% |")
    bound_delta=s["slot1_disabled_label_oracle"]["mean_ap10"]-s["original50"]["mean_ap10"]
    text += ["","`keep1`, `keep5` and `keep10` suppress admissions at exactly the named slot, retaining all other actual GCA actions. These whole-ranking replays do not rerun or synthesize model judgments and do not establish performance of a newly deployed controller.","",
        f"The slot1-disabled label oracle enumerates exactly81 allowed choices at slots5/10 per input, including retention. Its mean AP differs from Original50 by **{100*bound_delta:+.3f} percentage points**. It uses unavailable answers and is only a restricted capacity bound. Its displayed exposure is one AP-optimal tie-resolved ranking, not an exposure-optimal oracle.","",
        ("Protecting slot1 alone cannot make this restricted route beat the observed Original50 mean even with a perfect known-label chooser. A future architecture would need a different allowed action space or ranking mechanism; simply disabling the damaging head operation is insufficient." if bound_delta<=TOL else "The restricted route retains capacity above Original50, but that does not show that the frozen judge can identify useful choices. A slot1-protected controller would still be a separately specified, unvalidated development version."),"",
        "The204-input sensitivity, per-input records, source hashes, public-label transitions and contextual main-minus-suppression effects are in [the diagnostic JSON](../results/gca_development/posthoc_rank_diagnostics.json). Unknown images remain unjudged. No96-input supplement or129 old held-out family is used. These observations inform future work and do not overwrite the prespecified failure.",""]
    (ROOT/"research/gca_development_failure_diagnosis.md").write_text("\n".join(text))
    print(json.dumps({"posthoc":True,"cohorts":cohorts},indent=2))


if __name__=="__main__": main()
