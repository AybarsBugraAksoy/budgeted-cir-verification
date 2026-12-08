#!/usr/bin/env python3
"""Read-only extension distinguishing support saturation from tied raw margins."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/improvement_directions"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sigmoid(margin):
    if margin >= 0:
        return 1 / (1+math.exp(-margin))
    value=math.exp(margin)
    return value/(1+value)


def bf16_grid(value):
    bits=struct.unpack("<I",struct.pack("<f",value))[0]
    return bits & 0xffff == 0


def support_class(value):
    return "exact_zero" if value==0 else "exact_one" if value==1 else "interior"


def raw_journals(paths):
    result={}
    schema={}
    for path in paths:
        journal=rows(path)
        schema[str(path.relative_to(ROOT))]={"row_fields":sorted(journal[0]), "result_fields":sorted(journal[0]["result"])}
        for item in journal:
            if item["view_index"] != 0:
                continue
            key=(item["query_id"],item["candidate_id"])
            require(key not in result,"Duplicate original-instruction judgment")
            score=item["result"]
            t,f,p=score["true_logit"],score["false_logit"],score["score"]
            require(all(math.isfinite(value) for value in (t,f,p)),"Nonfinite journal value")
            require(sigmoid(t-f)==p,"Journal support does not match stable margin sigmoid")
            result[key]={"true_logit":t,"false_logit":f,"score":p,"margin":t-f}
    return result,schema


def prefix_diagnosis(inputs, raw, depth):
    per_input=[]; all_supports=[]; all_margins=[]; all_logits=[]
    boundary_supports=[]; max_tie_supports=[]; repeated_supports=[]
    collisions=[]
    for item in sorted(inputs,key=lambda row:row["query_id"]):
        supports=item["original_scores"][:depth]
        actual=[]
        for candidate,support in zip(item["candidate_ids"][:depth],supports):
            saved=raw[item["query_id"],candidate]
            require(saved["score"]==support,"Prepared support differs from actual original-instruction journal")
            actual.append(saved)
        margins=[saved["margin"] for saved in actual]
        all_supports.extend(supports); all_margins.extend(margins)
        all_logits.extend(value for saved in actual for value in (saved["true_logit"],saved["false_logit"]))
        support_groups=defaultdict(list)
        for support,margin in zip(supports,margins):
            support_groups[support].append(margin)
        groups=[]
        for support,values in sorted(support_groups.items(),reverse=True):
            if len(values)>1:
                repeated_supports.append(support)
                distinct=sorted(set(values))
                group={"support":support,"support_class":support_class(support),"candidate_entries":len(values),
                       "distinct_raw_margin_count":len(distinct),"raw_margin_min":min(distinct),"raw_margin_max":max(distinct)}
                groups.append(group)
                if len(distinct)>1:
                    collisions.append({"query_id":item["query_id"],**group})
        ordered=sorted(supports,reverse=True)
        boundary=ordered[9] if ordered[9]==ordered[10] else None
        if boundary is not None:
            boundary_supports.append(boundary)
        maximum=max(supports)
        if supports.count(maximum)>1:
            max_tie_supports.append(maximum)
        per_input.append({"query_id":item["query_id"],"depth":depth,
                          "distinct_support_levels":len(set(supports)),"distinct_raw_margins":len(set(margins)),
                          "boundary10_11_tie_support":boundary,
                          "boundary_tie_distinct_raw_margins":len(set(support_groups[boundary])) if boundary is not None else 0,
                          "repeated_support_groups":groups})
    def histogram(values):
        return [{"support":value,"support_class":support_class(value),"count":count}
                for value,count in sorted(Counter(values).items(),key=lambda pair:(-pair[1],-pair[0]))[:12]]
    distinct=[item["distinct_support_levels"] for item in per_input]
    return {"candidate_judgments":len(all_supports),"support_category_counts":dict(Counter(map(support_class,all_supports))),
            "global_distinct_support_levels":len(set(all_supports)),"global_distinct_raw_margins":len(set(all_margins)),
            "per_input_distinct_support_levels":{"min":min(distinct),"median":statistics.median(distinct),"mean":statistics.mean(distinct),"max":max(distinct)},
            "most_frequent_support_values":histogram(all_supports),
            "repeated_support_group_count":len(repeated_supports),"most_frequent_repeated_group_support_values":histogram(repeated_supports),
            "boundary10_11_tied_inputs":len(boundary_supports),"boundary_tie_support_category_counts":dict(Counter(map(support_class,boundary_supports))),
            "boundary_tie_support_values":histogram(boundary_supports),
            "tied_maximum_inputs":len(max_tie_supports),"maximum_tie_support_category_counts":dict(Counter(map(support_class,max_tie_supports))),
            "equal_support_groups_with_distinct_raw_margins":len(collisions),"probability_collision_groups":collisions,
            "boundary_tied_inputs_with_distinct_raw_margins":sum(item["boundary_tie_distinct_raw_margins"]>1 for item in per_input),
            "stored_logits_on_bf16_grid":sum(map(bf16_grid,all_logits)),"stored_logit_count":len(all_logits),
            "raw_margin_recovery_without_new_GPU": "No tied-support group contains different stored raw margins." if not collisions else "Some equal supports contain different stored raw margins; no ranking replay or AP claim performed."},per_input


def main():
    journals={name:sorted((ROOT/"results"/name/"shards").glob("shard_*/model_scores.jsonl.judgments.jsonl"))
              for name in ("development_full","breadth_development","breadth_fresh")}
    names=["research/improvement_tie_diagnostic_addendum_2026_11_23.md","scripts/diagnose_verifier_ties.py",
           "scripts/run_local_verifier.py","src/budgeted_cir.py","results/improvement_directions/empirical_diagnosis.json",
           "research/improvement_diagnostic_spec_2026_11_23.md","scripts/diagnose_improvement_opportunities.py",
           "results/adaptive_depth/development_inputs.jsonl","results/adaptive_depth/retrospective_supplement_inputs.jsonl"]
    names.extend(str(path.relative_to(ROOT)) for paths in journals.values() for path in paths)
    before={name:sha(ROOT/name) for name in sorted(set(names))}
    raw_old, schema_old=raw_journals(journals["development_full"])
    raw_late,schema_late=raw_journals(journals["breadth_development"])
    require(not set(raw_old).intersection(raw_late),"Old and late candidate judgments overlap")
    raw_dev={**raw_old,**raw_late}
    raw_supp,schema_supp=raw_journals(journals["breadth_fresh"])
    development=rows(ROOT/"results/adaptive_depth/development_inputs.jsonl")
    supplement=rows(ROOT/"results/adaptive_depth/retrospective_supplement_inputs.jsonl")
    result={"status":"PASS","document_date":"2026-11-23","extension_after_initial_diagnostic_observed":True,
            "new_neural_judgments":0,"new_policy_replays":0,"new_fits":0,
            "current_collector_casts_returned_logits_to_float32":True,
            "current_binary_score_uses_stable_python_sigmoid_of_margin":True,
            "journal_schema":{**schema_old,**schema_late,**schema_supp},"development":{},"retrospective_supplement":{}}
    details=[]
    for name,inputs,raw in (("development",development,raw_dev),("retrospective_supplement",supplement,raw_supp)):
        for depth in (20,50):
            result[name][str(depth)],records=prefix_diagnosis(inputs,raw,depth)
            details.extend({"cohort":name,**record} for record in records)
    after={name:sha(ROOT/name) for name in before}
    require(before==after,"Read-only source changed")
    result.update(source_hashes_unchanged=True,source_sha256=before,
                  interpretation="Stored resolution is compatible with BF16 final logits. Probability saturation and duplicate margins are distinguished; no full-precision or semantic improvement has been demonstrated.")
    (OUTPUT/"tie_diagnosis.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    (OUTPUT/"tie_diagnosis_per_input.jsonl").write_text("".join(json.dumps(item,ensure_ascii=False,allow_nan=False)+"\n" for item in details))
    print(json.dumps({"status":"PASS","source_hashes_unchanged":True,"output":str(OUTPUT/"tie_diagnosis.json")},indent=2))


if __name__=="__main__":
    main()
