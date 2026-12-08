#!/usr/bin/env python3
"""Audit the exact72 actual GCA contexts and describe the tiny DEV-only probe.

No population interval, held-out confirmation or semantic/AP guarantee is made.
Every selected input is retained; only complete actual model evidence is scored.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from grouped_setwise_admission import ABSTAIN, GCAPlan, LABELS, apply_evidence
from budgeted_cir import average_precision_at_k
import run_gca_setwise_pilot as collector


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path): return collector.rows(path)


def manual_ap(ranking, positives):
    if not positives or len(set(ranking)) != len(ranking):
        raise ValueError("AP needs unique results and a nonempty known-positive denominator")
    hits, numerator = 0, 0.
    for rank, candidate in enumerate(ranking[:10], 1):
        if candidate in positives:
            hits += 1
            numerator += hits / rank
    value = numerator / min(10, len(positives))
    if abs(value - average_precision_at_k(ranking, positives, 10)) > 1e-12:
        raise ValueError("Independent AP arithmetic differs from frozen AP implementation")
    return value


def metrics(ranking, positives, negatives):
    if positives & negatives: raise ValueError("Relevance label sets overlap")
    return {"ap10": manual_ap(ranking, positives),
            "explicit_negative_rate10": sum(cid in negatives for cid in ranking[:10]) / 10,
            "unjudged_rate10": sum(cid not in positives and cid not in negatives for cid in ranking[:10]) / 10}


def public_label(cid, positives, negatives):
    return "known_positive" if cid in positives else "explicit_negative" if cid in negatives else "unjudged"


def pointwise_controls(plan, cache, public):
    """Actual cached controls; challenger scores never enter the GCA plan/gate."""
    ids, scores = cache["candidate_ids"], cache["original_scores"]
    if (ids != public["candidate_ids"][:50] or len(set(ids)) != 50 or len(scores) != 50
            or list(plan.candidate_ids) != ids[:44]
            or list(plan.anchor_scores) != scores[:20]
            or any(isinstance(x, bool) or not isinstance(x, (int,float)) or not math.isfinite(x)
                   or not 0 <= x <= 1 for x in scores)):
        raise ValueError("Pointwise controls differ from actual aligned development scores")
    same = list(plan.baseline_ranking)
    for group in plan.groups:
        pool = group.candidate_ids
        winner = max(pool, key=lambda cid: (scores[ids.index(cid)], cid == group.incumbent_id, -ids.index(cid)))
        if winner != group.incumbent_id:
            a,b = group.incumbent_slot-1, ids.index(winner)
            same[a],same[b] = same[b],same[a]
    return {"original20": list(plan.baseline_ranking),
            **{f"original{k}":[ids[i] for i in sorted(range(k),key=lambda i:(-scores[i],i))] for k in (44,50)},
            "same_slot_pointwise44": same}


def summarize(metric_rows):
    grouped=defaultdict(lambda:defaultdict(list))
    for row in metric_rows: grouped[row["policy"]][row["intent_id"]].append(row)
    summaries, families = {}, []
    for policy, groups in grouped.items():
        if len(groups)!=2 or any(len(x)!=6 for x in groups.values()):
            raise ValueError("Must retain both complete six-wording families in every policy")
        local=[]
        for intent, values in sorted(groups.items()):
            row={"policy":policy,"intent_id":intent,
                 "mean_ap10":statistics.mean(v["ap10"] for v in values),
                 "worst_wording_ap10":min(v["ap10"] for v in values),
                 "explicit_negative_rate10":statistics.mean(v["explicit_negative_rate10"] for v in values),
                 "unjudged_rate10":statistics.mean(v["unjudged_rate10"] for v in values)}
            local.append(row);families.append(row)
        summaries[policy]={k:statistics.mean(r[k] for r in local) for k in
                           ("mean_ap10","worst_wording_ap10","explicit_negative_rate10","unjudged_rate10")}
    return summaries,families


def csv_write(path, values):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)


def audit(directory):
    protocol_path=directory/"protocol.json";digest=sha(protocol_path)
    if protocol_path.with_suffix(".sha256").read_text().split()[0]!=digest:
        raise ValueError("GCA source protocol sidecar mismatch")
    manifest_path,input_path=directory/"manifest.json",directory/"inputs.jsonl"
    prompt_path=ROOT/"prompts/gca_setwise_v1.json"
    args=SimpleNamespace(protocol=protocol_path,protocol_sha256=digest,manifest=manifest_path,inputs=input_path,prompt=prompt_path)
    collector.verify_sources(protocol_path,digest,[Path(__file__),ROOT/"results/breadth_development/rankings.jsonl"])
    _,manifest,prompt,inputs,image_records=collector.validate_inputs(args)
    if (manifest["query_count"]!=12 or manifest["family_count"]!=2 or manifest["group_count"]!=36
            or manifest["expected_judgments"]!=72 or len(inputs)!=72):
        raise ValueError("Require exact12-query/36-group/72-context GCA runtime probe")
    output=directory/"setwise_scores.jsonl"
    companion=lambda suffix: output.with_suffix(output.suffix+suffix)
    provenance=json.loads(companion(".provenance.json").read_text())
    config=provenance["configuration"];fp=provenance["run_fingerprint"]
    if collector.frozen.fingerprint(config)!=fp: raise ValueError("Inference configuration fingerprint changed")
    bindings={"protocol_sha256":digest,"manifest_sha256":sha(manifest_path),"inputs_sha256":sha(input_path),
        "prompt_sha256":sha(prompt_path),"script_sha256":sha(Path(collector.__file__)),
        "scorer_sha256":sha(Path(collector.gca_verifier.__file__)),"frozen_loader_sha256":sha(Path(collector.frozen.__file__))}
    if any(config.get(k)!=v for k,v in bindings.items()): raise ValueError("Actual inference source bindings changed")
    baseline=json.loads((ROOT/"results/development_full/shards/shard_0/model_scores.jsonl.provenance.json").read_text())["configuration"]
    for field in ("model_id","model_path","model_revision","dtype","attention_implementation","min_pixels","max_pixels","seed","model_files","packages"):
        if config[field]!=baseline[field]: raise ValueError(f"Checkpoint initialization profile changed: {field}")
    if (config.get("images")!=image_records or config.get("new_pointwise_scoring_used") is not False
            or config.get("batch_size")!=1 or config.get("max_input_tokens")!=8192
            or config.get("images_per_context")!=10
            or config.get("format_guard_requires_allowed_global_greedy") is not True):
        raise ValueError("Frozen GCA actual-image/profile contract changed")
    intended={collector.key(r):r for r in inputs}
    journal=collector.load_journal(companion(".judgments.jsonl"),fp,intended,prompt["min_label_mass"])
    if set(journal)!=set(intended) or len(journal)!=72:
        raise ValueError("No AP output before all72 actual judgments are complete")
    cached=rows(output)
    if (len(cached)!=72 or len({collector.key(r) for r in cached})!=72
            or [collector.key(r) for r in cached]!=[collector.key(r) for r in inputs]
            or any(r!=journal.get(collector.key(r)) for r in cached)):
        raise ValueError("Actual cache differs from complete ordered journal")
    vocab=json.loads((Path(config["model_path"])/"tokenizer.json").read_text())["model"]["vocab"]
    expected_ids={name:vocab[name] for name in LABELS}
    if any(r["result"]["label_token_ids"]!=expected_ids for r in cached):
        raise ValueError("Actual answer IDs differ from pinned tokenizer vocabulary")
    batches=rows(companion(".batches.jsonl"))
    if (len(batches)!=72 or any(b["run_fingerprint"]!=fp or b["batch_size"]!=1 or b["image_slots"]!=10 for b in batches)
            or [b["batch_offset"] for b in batches]!=list(range(72))):
        raise ValueError("Require72 distinct actual single-context batches without hidden retries")
    for record,batch in zip(cached,batches):
        result=record["result"];grids=result["image_grid_thw"];merge=result["spatial_merge_size"]
        if (isinstance(merge,bool) or not isinstance(merge,int) or merge<1
                or len(grids)!=10 or any(len(g)!=3 or any(isinstance(x,bool) or not isinstance(x,int) or x<1 for x in g) for g in grids)
                or [math.prod(g)//(merge*merge) for g in grids]!=result["visual_tokens_per_image"]
                or sum(result["visual_tokens_per_image"])!=result["visual_tokens"]
                or not 1<=result["input_tokens"]<=8192):
            raise ValueError("Actual ten-image grids/visual-token alignment is invalid")
        for field in ("input_tokens","visual_tokens","image_grid_thw","spatial_merge_size"):
            if batch[field]!=result[field]: raise ValueError("Actual batch and judgment token/grid identity differs")
        digest_text=result.get("actual_prompt_sha256","")
        if len(digest_text)!=64 or any(c not in "0123456789abcdef" for c in digest_text):
            raise ValueError("Missing actual rendered-prompt fingerprint")
    # Images differ across groups; rendered template text is identical for each
    # query's six contexts because it contains generic A..I image placeholders.
    prompt_hashes=defaultdict(set)
    for record in cached: prompt_hashes[record["query_id"]].add(record["result"]["actual_prompt_sha256"])
    if any(len(v)!=1 for v in prompt_hashes.values()): raise ValueError("Actual rendered prompt unexpectedly changed within an input")
    failures=companion(".failures.jsonl")
    if failures.exists() and failures.read_text().strip(): raise ValueError("Inference failures require additional cost review")
    summary=json.loads(companion(".summary.json").read_text())
    if (summary.get("event")!="complete" or summary.get("run_fingerprint")!=fp or summary.get("selected_queries")!=12
            or summary.get("successful_contexts")!=72 or summary.get("expected_contexts")!=72
            or summary.get("actual_new_image_slots")!=720 or summary.get("logical_reused_pointwise_judgments")!=240
            or summary.get("confirmatory_AP_claim") is not False or summary.get("resumed_before_this_process") is not False
            or summary.get("new_contexts_this_process")!=72):
        raise ValueError("Summary does not establish complete unretried actual GCA collection")
    return manifest,config,cached,batches,summary,provenance,bindings


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=ROOT/"results/gca_smoke")
    parser.add_argument("--report",type=Path,default=ROOT/"research/gca_pilot_results.md")
    args=parser.parse_args();directory=args.directory.resolve()
    manifest,config,cached,batches,runtime_summary,provenance,bindings=audit(directory)
    public=collector.keyed(rows(ROOT/"results/breadth_development/coverage/top100_manifest.jsonl"))
    pointwise=collector.keyed(rows(ROOT/"results/breadth_development/rankings.jsonl"))
    by_group=defaultdict(list)
    for row in cached:
        by_group[row["query_id"],row["group_id"]].append({**{k:v for k,v in row.items() if k not in ("result","run_fingerprint","input_fingerprint")},
            **{k:row["result"][k] for k in ("label_logits","label_mass","greedy_is_allowed")}})
    metric_rows,decisions,query_results,deltas=[],[],[],[]
    reasons=Counter();order_agreement=0;accepted_disagreement=0;canonical_winners=Counter()
    for source in manifest["queries"]:
        plan=GCAPlan.from_mapping(source);original=public[plan.query_id]
        for field in ("intent_id","reference_group","reference_signature","reference_image","instruction","positives","negatives"):
            if source[field]!=original[field]: raise ValueError(f"Analysis metadata changed: {field}")
        evidence={g.group_id:{"query_id":plan.query_id,"group_id":g.group_id,"observations":by_group[plan.query_id,g.group_id]} for g in plan.groups}
        result=apply_evidence(plan,evidence)
        if not result["evidence_complete"] or result["setwise_contexts_observed"]!=6:
            raise ValueError("Incomplete actual observations cannot become GCA policy metrics")
        positive,negative=set(source["positives"]),set(source["negatives"])
        rankings={**pointwise_controls(plan,pointwise[plan.query_id],original),"gca":result["ranking"]}
        local={}
        for policy,ranking in rankings.items():
            local[policy]=metrics(ranking,positive,negative)
            metric_rows.append({"query_id":plan.query_id,"intent_id":source["intent_id"],"reference_group":source["reference_group"],"policy":policy,**local[policy]})
        delta=local["gca"]["ap10"]-local["original20"]["ap10"];deltas.append(delta)
        for decision,group in zip(result["decisions"],plan.groups):
            reasons[decision["reason"]]+=1
            choices=[]
            for obs in evidence[group.group_id]["observations"]:
                maximum=max(obs["label_logits"].values())
                winners=sorted(ABSTAIN if label=="U" else obs["candidate_label_map"][label] for label,value in obs["label_logits"].items() if value==maximum)
                choices.append(winners)
                canonical_winners.update(winners if len(winners)==1 else ["<tie>"])
            same_order=choices[0]==choices[1];order_agreement+=int(same_order)
            accepted_disagreement+=int(decision["accepted"] and not same_order)
            winner=decision["selected_candidate_id"]
            isolated=None
            if winner is not None:
                trial=list(plan.baseline_ranking);a,b=group.incumbent_slot-1,plan.candidate_ids.index(winner)
                trial[a],trial[b]=trial[b],trial[a]
                isolated=manual_ap(trial,positive)-local["original20"]["ap10"]
            decisions.append({"query_id":plan.query_id,"intent_id":source["intent_id"],
                "group_id":group.group_id,"incumbent_id":group.incumbent_id,"incumbent_slot":group.incumbent_slot,
                "accepted":decision["accepted"],"selected_candidate_id":winner,"reason":decision["reason"],
                "observed_contexts":decision["observed_contexts"],"score_margin":decision.get("score_margin"),
                "pooled_choice_scores":json.dumps(decision["pooled_choice_scores"],sort_keys=True),
                "forward_canonical_argmax":json.dumps(choices[0]),"reverse_canonical_argmax":json.dumps(choices[1]),
                "canonical_argmax_sets_agree":same_order,
                "selected_public_label":public_label(winner,positive,negative) if winner else "no_admission",
                "incumbent_public_label":public_label(group.incumbent_id,positive,negative),
                "isolated_known_ap10_delta_if_swapped":isolated})
            actual=[r for r in cached if r["query_id"]==plan.query_id and r["group_id"]==group.group_id]
            if decision["accepted"] and any(not r["result"]["format_guard_passed"] for r in actual):
                raise ValueError("An admission bypassed actual full-vocabulary format guards")
        query_results.append({**result,"intent_id":source["intent_id"],"gca_minus_original20_ap10":delta})
    if len(query_results)!=12 or sum(r["setwise_contexts_observed"] for r in query_results)!=72:
        raise ValueError("A selected input or actual context was omitted")
    summaries,family_rows=summarize(metric_rows)
    accepted=[d for d in decisions if d["accepted"]];masses=[r["result"]["label_mass"] for r in cached]
    result={"study":"ACTUAL_FROZEN_GCA_DEVELOPMENT_EXECUTION_SMOKE","execution_integrity_passed":True,
        "population_accuracy_success_declared":False,"query_count":12,"families":2,"group_count":36,
        "actual_new_setwise_prompts":72,"actual_new_image_presentations":720,
        "cached_real_pointwise_scores_reused":240,"logical_ranking_prompts_whole_panel":312,
        "logical_image_presentations_whole_panel":1200,"per_query_ranking_prompts":26,
        "per_query_image_presentations":100,"distinct_candidate_images_per_query":44,
        "summaries":summaries,"accepted_replacements":len(accepted),"admission_reason_counts":dict(reasons),
        "known_ap_inputs_helped":sum(d>0 for d in deltas),"known_ap_inputs_harmed":sum(d<0 for d in deltas),
        "known_ap_inputs_unchanged":sum(d==0 for d in deltas),
        "accepted_isolated_known_ap_helpful":sum(d["isolated_known_ap10_delta_if_swapped"]>0 for d in accepted),
        "accepted_isolated_known_ap_harmful":sum(d["isolated_known_ap10_delta_if_swapped"]<0 for d in accepted),
        "accepted_isolated_known_ap_neutral":sum(d["isolated_known_ap10_delta_if_swapped"]==0 for d in accepted),
        "order_canonical_argmax_set_agreement":{"consistent":order_agreement,"total":36},
        "accepted_despite_order_argmax_disagreement":accepted_disagreement,
        "raw_unique_canonical_winner_or_tie_counts":dict(canonical_winners),
        "raw_argmax_label_counts":dict(Counter(r["result"]["label"] for r in cached)),
        "answer_label_mass":{"min":min(masses),"mean":statistics.mean(masses),"max":max(masses),
           "format_guard_failures":sum(not r["result"]["format_guard_passed"] for r in cached),
           "outside_global_greedy_tokens":sum(not r["result"]["greedy_is_allowed"] for r in cached)},
        "actual_label_token_ids":cached[0]["result"]["label_token_ids"],
        "actual_setwise_runtime":{"gpu_forward_seconds":sum(b["gpu_forward_seconds"] for b in batches),
           "preprocessing_seconds":sum(b["preprocessing_seconds"] for b in batches),
           "recorded_input_tokens":sum(b["input_tokens"] for b in batches),
           "recorded_visual_tokens":sum(b["visual_tokens"] for b in batches),
           "max_input_tokens":max(r["result"]["input_tokens"] for r in cached),
           "peak_memory_allocated_bytes":max(b["peak_memory_allocated_bytes"] for b in batches),
           "final_process_wall_seconds":runtime_summary["wall_seconds"],
           "scope":"Setwise collection only; excludes cached pointwise stage and initial contract validation; no end-to-end or FLOP equivalence claimed"},
        "control_costs":{"original20":{"pointwise_prompts":20,"image_presentations":40},
           "original44":{"pointwise_prompts":44,"image_presentations":88},
           "original50":{"pointwise_prompts":50,"image_presentations":100},
           "same_slot_pointwise44":{"pointwise_prompts":44,"image_presentations":88}},
        "protocol_sha256":bindings["protocol_sha256"],"setwise_cache_sha256":sha(directory/"setwise_scores.jsonl"),
        "setwise_journal_sha256":sha(directory/"setwise_scores.jsonl.judgments.jsonl"),
        "analysis_script_sha256":sha(Path(__file__)),"slurm_job_id":provenance.get("slurm_job_id"),
        "scope":"Tiny hash-selected development runtime/behavior probe only. No population CI, unseen-query confirmation, calibrated risk or accuracy-success declaration. Public labels are incomplete; unjudged is not negative. Isolated known-AP changes are retrospective and nonadditive. Reversal leaves the central candidate fixed. Structural swaps do not guarantee AP or semantic correctness."}
    csv_write(directory/"per_query_policy_metrics.csv",metric_rows)
    csv_write(directory/"per_family_policy_metrics.csv",family_rows)
    csv_write(directory/"group_decisions.csv",decisions)
    (directory/"controller_results.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in query_results))
    (directory/"analysis_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    report=["# Actual GCA development execution probe","",
        "**Descriptive runtime/behavior evidence only: 12 inputs in two complete development families. No population accuracy or robustness success is declared.**","",
        "The separately frozen controller reused 240 actual original20 scores and collected 72 new setwise contexts, each containing the reference and nine candidate images. All three fixed groups were scored in hash-permuted and reversed orders for every selected input.","",
        "| Method | Mean AP@10 | Observed worst-wording AP@10 | Explicit negatives@10 | Unjudged@10 |",
        "|---|---:|---:|---:|---:|"]
    for policy,value in summaries.items():
        report.append("| "+policy+" | "+" | ".join(f"{100*value[k]:.3f}%" for k in ("mean_ap10","worst_wording_ap10","explicit_negative_rate10","unjudged_rate10"))+" |")
    report += ["",f"GCA accepted **{len(accepted)}** of 36 possible replacements. Known-positive AP improved on {result['known_ap_inputs_helped']} inputs, decreased on {result['known_ap_inputs_harmed']}, and was unchanged on {result['known_ap_inputs_unchanged']}. Those counts describe this already observed development probe.","",
        "Decision reasons: "+", ".join(f"{k}: {v}" for k,v in reasons.items())+".","",
        f"Canonical argmax sets agree across orders in {order_agreement}/36 groups. Accepted replacements despite raw order disagreement: {accepted_disagreement}. GCA pools identity-mapped conditional probabilities; it does not require per-order argmax agreement. Minimum actual ten-label mass: {min(masses):.6f}; format failures: {result['answer_label_mass']['format_guard_failures']}. Full-vocabulary greedy membership is checked in addition to mass. These guards are not relevance calibration.","",
        "The controller makes at most three exact swaps at baseline slots 1, 5 and 10. Retained anchors keep their positions and the full44-item ranking remains a permutation. There is no protected prefix, AP or semantic guarantee. The second presentation reverses a stable hash permutation that includes the incumbent; its central candidate keeps the same position.","",
        "Physical new collection uses 72 prompts and 720 image presentations. Logical full-method accounting adds 240 reused pointwise judgments and 480 image presentations: **312 prompts and 1,200 image presentations** across12 inputs, or **26 prompts/100 presentations per input**. Original44 and same-slot pointwise44 each require44 prompts/88 presentations; original50 requires50/100. Presentation counts are not compute or latency equivalences.","",
        f"Actual new setwise collection recorded {result['actual_setwise_runtime']['gpu_forward_seconds']:.3f} synchronized GPU-forward seconds, {result['actual_setwise_runtime']['preprocessing_seconds']:.3f} preprocessing seconds, {result['actual_setwise_runtime']['recorded_input_tokens']:,} input tokens and {result['actual_setwise_runtime']['recorded_visual_tokens']:,} visual tokens. This excludes the cached pointwise stage and does not measure full deployment latency.","",
        "Every source/protocol/model binding, planned key, complete actual journal/cache row, ten-label logits/logprobs/full-vocabulary normalizer/token IDs, nine candidate identities, original instruction, image hash, ten-image grid, token total and batch passed validation. AP is independently calculated and cross-checked against the frozen implementation. No missing observation is synthesized.","",
        "Public annotations are incomplete. Unjudged results are not certified negatives. Individual replacement known-AP utilities are retrospective and nonadditive. Parameters were not selected using the96 supplemental inputs or129 observed held-out families. The logical next evaluation requires an independent cohort and meaningful controls; this probe cannot establish generalization.","",
        "Evidence: [analysis summary](../results/gca_smoke/analysis_summary.json), [group decisions](../results/gca_smoke/group_decisions.csv), [per-query metrics](../results/gca_smoke/per_query_policy_metrics.csv), [controller traces](../results/gca_smoke/controller_results.jsonl).",""]
    args.report.write_text("\n".join(report))
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()
