#!/usr/bin/env python3
"""Reproduce manually AI-authored source programs, not a deployment planner.

The only data inputs are a strict query-only projection and its six reference
images. Fixed per-query declarations below preserve exact source support and
an explicit source-only self-review. No candidate or label cache is opened.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
from change_keep_program import (SCHEMA_VERSION, canonical_sha256, instruction_sha256,
                                 judgment_budget, make_requirement, validate_program,
                                 validate_projection)

PROJECTION=ROOT / "results/precision_probe/query_projection.jsonl"
OUTPUT=ROOT / "results/change_keep_pilot"

OBSERVATIONS={
    "537eb9fbd030777d43adec75d9a3fb51":
        "The reference shows two angular open spiral forms with a rose-gold/peach metallic-looking surface. Actual material composition is not certified.",
    "7462997f8f0d5cf599e9f47193b6d13a":
        "The reference shows a dark director-style folding chair with armrests, rectangular back and crossed lower supports. Its background is incidental.",
    "8c075a2d8f4589e00f46844d92d737f9":
        "The reference target is a large soft brown tote with long flat handles, worn over a person's shoulder outdoors. Person, outfit and outdoor setting are not the product identity.",
    "2f16f0f5681a469cf91adc3c22e0ca3d":
        "The reference is a recipe collage with long pasta and red chunky sauce in the upper photograph and a pan of red chunky sauce below. Exact hidden ingredients or proportions are not established.",
    "14e97b684ac833b1a90c00f31bbb3cc5":
        "The reference shows reddish-brown barbecue sauce and a brush, with legible Kansas City BBQ Sauce text. Flavor and ingredient composition are not visually certified.",
    "83da8e56fbf25f81b9577516462df1d6":
        "The reference shows a wood-framed upholstered armchair with armrests, a high back and an extended footrest. Exact wood tone, fabric color and footrest position are not independently required by the terse style requests.",
}

# Each tuple is (normalized predicate, exact original instruction support).
# These declarations are source interpretations, not model-generated outputs.
DECLARATIONS={
    "00656":([("The candidate is lighting or a light fixture visibly based on the reference piece.","Turn this item into lighting")],[]),
    "00657":([("The candidate turns the referenced piece into lighting.","turn this into lighting")],[]),
    "00658":([("The candidate is a light made from or visually based on the referenced piece.","Make a light from this piece")],[]),
    "00659":([("The candidate transforms the referenced piece into a light fixture.","transform this into a light fixture")],[]),
    "00660":([("The candidate is lighting based on the reference.","Create lighting")],
              [("The candidate retains the reference color palette.","colors"),
               ("The candidate retains the reference material aesthetic without assuming a certified material composition.","material aesthetic"),
               ("The candidate preserves a recognizable reference silhouette while translating it into lighting.","silhouette shown in this reference")]),
    "00661":([("The candidate is a lighting fixture that translates the reference form language into an illuminated object.","design a lighting fixture that translates the form language of the image into an illuminated object")],
              [("The candidate retains the reference color palette.","retaining the colors"),
               ("The candidate retains the reference material aesthetic.","material aesthetic of the image")]),
    "02202":([("The candidate presents a more luxurious version of the reference chair.","Make this chair more luxurious")],[]),
    "02203":([("The candidate is a luxury version of the reference chair.","luxury version of this chair")],[]),
    "02204":([("The candidate makes the referenced chair look more high-end.","this chair to look more high-end")],[]),
    "02205":([("The candidate is a more luxurious rendition of the reference chair.","this chair be made more luxurious")],[]),
    "02206":([("The candidate gives the chair a more refined, upscale interpretation.","more refined, upscale interpretation")],
              [("The candidate retains the recognizable underlying reference chair design while allowing upscale material or finish changes.","this same chair design")]),
    "02207":([("The candidate is a premium, luxury variant of the reference chair.","premium, luxury variant"),
               ("The candidate uses higher-end-looking materials and finishes relative to the reference; no specific material or ornament is mandatory.","using higher-end materials and finishes")],[]),
    "02560":([("The candidate presents the referenced item in a product-photography presentation.","product shot")],
              [("The candidate depicts the same visually referenced tote, allowing a different photographic setting, staging, person or viewing angle.","of this")]),
    "02561":([("The candidate is a product shot of the referenced item.","product shot")],
              [("The candidate depicts the visually referenced tote, allowing photography and staging changes.","this")]),
    "02562":([("The candidate is a product photograph of the tote.","product photo")],
              [("The candidate depicts the same visually referenced tote while allowing a different photographic context.","this tote")]),
    "02563":([("The candidate is a product image of the bag.","product image")],
              [("The candidate depicts the same visually referenced bag while allowing a different photographic context.","this bag")]),
    "02564":([("The candidate presents the tote in a catalog-style studio image.","catalog-style studio image")],
              [("The candidate retains the visually referenced tote while allowing studio staging changes.","this same tote")]),
    "02565":([("The candidate is an e-commerce product photograph of the source item.","e-commerce product photograph"),
               ("The candidate photograph is high-resolution.","high-resolution")],
              [("The candidate depicts the specific visually referenced item.","this specific item from the image")]),
    "03352":([("The candidate presents the referenced dish with elegant plating.","elegant plating")],
              [("The candidate retains the visually referenced dish while allowing a changed plating arrangement, rather than substituting an unrelated food.","this dish")]),
    "03353":([("The candidate plates the spaghetti elegantly.","Plate this spaghetti elegantly")],
              [("The candidate retains the referenced spaghetti dish while allowing replating.","this spaghetti")]),
    "03354":([("The candidate gives the referenced pasta a fancy presentation on the plate.","look fancy on the plate")],
              [("The candidate retains the referenced pasta dish while allowing replating.","this pasta")]),
    "03355":([("The candidate plates the spaghetti elegantly for a refined presentation.","elegantly for a refined presentation")],
              [("The candidate retains the referenced spaghetti dish while allowing replating.","this spaghetti")]),
    "03356":([("The candidate serves the dish with refined, restaurant-style plating.","refined, restaurant-style plating")],
              [("The candidate keeps the referenced dish intact while changing presentation; do not infer an exact hidden recipe.","keeping it intact")]),
    "03357":([("The candidate uses elevated, fine-dining plating for the reference dish.","elevated, fine-dining plating")],
              [("The candidate retains the visibly referenced dish color palette.","keeping its color palette and components unchanged"),
               ("The candidate retains the visibly referenced dish components; no unobserved recipe ingredient or proportion is inferred.","keeping its color palette and components unchanged")]),
    "03364":([("The candidate converts the referenced barbecue sauce to Carolina style.","Convert to Carolina style")],[]),
    "03365":([("The candidate depicts Carolina-style barbecue sauce.","Carolina-style BBQ sauce")],[]),
    "03366":([("The candidate makes the referenced barbecue sauce Carolina style.","Make this BBQ sauce Carolina style")],[]),
    "03367":([("The candidate turns the referenced sauce into Carolina style.","turn this sauce into Carolina style")],[]),
    "03368":([("The candidate shows the reference barbecue sauce converted from Kansas City to Carolina style.","converted from Kansas City to Carolina style")],[]),
    "03369":([("The candidate is a Carolina-style rendition of the reference barbecue sauce.","Carolina-style rendition of this barbecue sauce")],
              [("The candidate remains in the barbecue-sauce context rather than substituting an unrelated food.","preserving the sauce context")]),
    "03484":([("The candidate restyles the referenced chair in a Scandinavian aesthetic.","Make this chair Scandinavian style")],[]),
    "03485":([("The candidate gives the referenced chair a Scandinavian design aesthetic.","Make this chair Scandinavian")],[]),
    "03486":([("The candidate turns the reference chair into a Nordic style.","Turn this chair into Nordic style")],[]),
    "03487":([("The candidate shows the reference chair in a Scandinavian aesthetic.","this chair look in a Scandinavian aesthetic")],[]),
    "03488":([("The candidate presents the chair in Scandinavian style.","presented in Scandinavian style")],
              [("The candidate preserves the recognizable underlying reference chair design while allowing a Scandinavian restyling.","The same chair")]),
    "03489":([("The candidate restyles the referenced item in a Scandinavian design aesthetic.","into a Scandinavian design aesthetic")],
              [("The candidate retains the overall reference chair form; exact palette and footrest position are not separately imposed.","retaining its overall form")]),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return (json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode("utf-8")


def main():
    rows=[json.loads(line) for line in PROJECTION.read_text().splitlines() if line.strip()]
    for row in rows:
        validate_projection(row)
    if len(rows)!=36 or len({r["component_id"] for r in rows})!=6 or set(DECLARATIONS)!={r["query_id"] for r in rows}:
        raise ValueError("This manually authored source-program artifact requires the fixed complete36-input projection")
    source_hashes={str(PROJECTION.relative_to(ROOT)):sha(PROJECTION),
                   "src/change_keep_program.py":sha(ROOT / "src/change_keep_program.py"),
                   "scripts/prepare_change_keep_programs.py":sha(Path(__file__))}
    for row in rows:
        source_hashes[row["reference_image_path"]]=sha(Path(row["reference_image_path"]))
    raw_records=[]; reviewed_records=[]; changes=[]
    for row in sorted(rows,key=lambda r:r["query_id"]):
        qid=row["query_id"]; instruction=row["instruction"]
        proposed_changes,proposed_keeps=DECLARATIONS[qid]
        observation=OBSERVATIONS[row["reference_signature"]]
        raw={"schema_version":SCHEMA_VERSION,"query_id":qid,"component_id":row["component_id"],
             "source":{"instruction":instruction,"instruction_sha256":instruction_sha256(instruction),
                       "reference_signature":row["reference_signature"],"reference_image_path":row["reference_image_path"],
                       "reference_image_sha256":source_hashes[row["reference_image_path"]],
                       "projection_path":str(PROJECTION.relative_to(ROOT)),"projection_sha256":source_hashes[str(PROJECTION.relative_to(ROOT))]},
             "requested_changes":[make_requirement(f"change{i}",predicate,instruction,span,observation)
                                  for i,(predicate,span) in enumerate(proposed_changes,1)],
             "required_keeps":[make_requirement(f"keep{i}",predicate,instruction,span,observation)
                               for i,(predicate,span) in enumerate(proposed_keeps,1)],
             "unresolved":[],"status":"ready","fallback_reason":"",
             "authoring":{"method":"AI-authored from source-only projection and reference image",
                          "author":"semantic_pilot_prepare_audit AI agent",
                          "independent_human_certification":False,"new_neural_planning_calls":0,
                          "planning_latency_measured":False,
                          "scope":"Fixed manual per-query declarations; not a deployed automatic program compiler. Earlier aggregate project context is inherited."},
             "review":{"status":"pending","independent_human_review":False}}
        if qid.startswith("022") or qid.startswith("034"):
            raw["unresolved"].append({"issue":"Style or luxury is an aesthetic judgment; no fixed gold, leather, pale-wood or color rule is introduced.","blocks_execution":False})
        if qid in {"03364","03365","03366","03367","03368","03369"}:
            raw["unresolved"].append({"issue":"Carolina regional style may involve recipe or flavor properties not certified by the reference image; no single mustard/yellow visual rule is assumed.","blocks_execution":False})
        if qid=="02565":
            raw["unresolved"].append({"issue":"Actual high resolution cannot be certified from a resized model view or a manually authored predicate alone.","blocks_execution":False})
        validate_program(raw,row,source_hashes[row["reference_image_path"]])
        reviewed=copy.deepcopy(raw)
        notes=["Reviewed exact source spans and visible reference observations without reading candidates, labels, ranks or model outcomes.",
               "No incidental background/pose/person/overlay is made a hard requirement; native wordings are not forced into one shared program."]
        fields=[]
        if qid in {"03364","03365","03366","03367","03368","03369"}:
            reviewed["status"]="fallback_original20"
            reviewed["fallback_reason"]="The source does not establish one faithful visually verifiable Carolina-style predicate; retain the original20 method rather than inventing a regional color/ingredient rule."
            reviewed["unresolved"][-1]["blocks_execution"]=True
            fields=["status","fallback_reason","unresolved.blocks_execution"]
            notes.append("Changed to source-faithfulness fallback: regional flavor/recipe ambiguity is blocking for this constraint program, not resolved by inspecting candidates.")
        elif qid=="02565":
            reviewed["status"]="fallback_original20"
            reviewed["fallback_reason"]="High-resolution is an explicit required property that the planned resized visual check cannot certify; do not silently replace it with generic attractive photography."
            reviewed["unresolved"][-1]["blocks_execution"]=True
            fields=["status","fallback_reason","unresolved.blocks_execution"]
            notes.append("Changed to source-faithfulness fallback to preserve the explicit high-resolution requirement.")
        elif qid.startswith("025"):
            notes.append("Presentation-only this-item referent supports preserving the tote; the photographic context may change and no person-removal or white-background rule is imposed.")
        elif qid in {"00660","00661"}:
            notes.append("Color/material-aesthetic/form requirements are supported by this wording; actual metal composition and number of lamps are not inferred.")
        else:
            notes.append("The normalized predicates preserve this wording's requirements; any aesthetic subjectivity remains explicit.")
        reviewed["review"]={"status":"accepted_ai_source_only" if reviewed["status"]=="ready" else "fallback_ai_source_only",
                            "independent_human_review":False,"reviewer":"same AI source-program author; not independent human certification",
                            "raw_program_sha256":canonical_sha256(raw),"changed_fields":fields,"notes":notes}
        validate_program(reviewed,row,source_hashes[row["reference_image_path"]],raw_program=raw,require_review=True)
        raw_records.append(raw); reviewed_records.append(reviewed)
        if fields:
            changes.append({"query_id":qid,"changed_fields":fields,"reason":reviewed["fallback_reason"]})
    for name,digest in source_hashes.items():
        if sha(Path(name) if Path(name).is_absolute() else ROOT / name)!=digest:
            raise ValueError("Source changed during program preparation")
    ready=[r for r in reviewed_records if r["status"]=="ready"]
    keep=[r for r in ready if r["required_keeps"]]
    payloads={"programs_raw.jsonl":b"".join(encoded(r) for r in raw_records),
              "programs_reviewed.jsonl":b"".join(encoded(r) for r in reviewed_records)}
    summary={"status":"PASS","phase":"source-program preparation only, not a frozen semantic scoring study",
             "document_date":"2026-11-23","queries":36,"components":6,"unique_reference_images_viewed":6,
             "raw_ready_queries":len(raw_records),"reviewed_ready_queries":len(ready),
             "reviewed_fallback_original20_queries":36-len(ready),"ready_with_keep_channel":len(keep),
             "ready_without_keep_channel":len(ready)-len(keep),
             "full_logical_judgments_including_fallback_original20":sum(judgment_budget(r) for r in reviewed_records),
             "new_semantic_judgments_if_only_ready_programs_collected":sum(judgment_budget(r) for r in ready),
             "candidate_pool_size":20,"new_neural_planning_calls":0,"new_candidate_scoring_calls":0,
             "planning_latency_measured":False,"independent_human_certification":False,
             "review_is_same_AI_author_self_review":True,"review_changes":changes,
             "authoring_data_boundary":"Exactly the query-only projection and its six reference images; no candidate/label/rank/score/outcome data read for authoring or review.",
             "inherited_context_limit":"The agent inherits prior broad project aggregate context; no global blindness claim is made.",
             "source_sha256":source_hashes,"source_hashes_unchanged":True,
             "artifact_sha256":{name:hashlib.sha256(value).hexdigest() for name,value in payloads.items()},
             "semantic_faithfulness_certified_by_schema":False,
             "ready_for_neural_collection_without_further_freeze":False}
    payloads["program_preparation_summary.json"]=(json.dumps(summary,indent=2,ensure_ascii=False)+"\n").encode("utf-8")
    OUTPUT.mkdir(exist_ok=True,parents=True)
    for name,value in payloads.items():
        path=OUTPUT / name
        if path.exists() and path.read_bytes()!=value:
            raise ValueError(f"Refusing to overwrite changed authored program artifact: {path}")
    for name,value in payloads.items():
        (OUTPUT / name).write_bytes(value)
    print(json.dumps({key:summary[key] for key in ("status","queries","reviewed_ready_queries","reviewed_fallback_original20_queries","ready_with_keep_channel","ready_without_keep_channel","full_logical_judgments_including_fallback_original20","new_semantic_judgments_if_only_ready_programs_collected")},indent=2))


if __name__=="__main__":
    main()
