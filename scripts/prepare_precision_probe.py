#!/usr/bin/env python3
"""Prepare a fixed, outcome-independent same-state readout precision probe.

Inference rows contain only the reference, instruction, candidate identity and
physical retrieval rank. Public labels and historical supports are kept in a
separate evaluation file; semantic-program preparation receives a third,
strictly source-only projection.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
SELECTION_SALT="precision-probe-components-v1"
SHARD_SALT="precision-probe-shards-v1"
READOUTS=("full_bf16","two_row_bf16","two_row_fp32")
PROJECTION_FIELDS=("query_id","component_id","reference_signature","reference_image_path","instruction")


def require(condition,message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def unique_rows(rows):
    indexed={}
    for row in rows:
        qid=row["query_id"]
        require(isinstance(qid,str) and qid and qid not in indexed,"Missing or duplicate query identity")
        indexed[qid]=row
    return indexed


def select_components(rows,count=6):
    groups=defaultdict(list)
    for row in rows:
        require(isinstance(row["component_id"],str) and row["component_id"],"Invalid component identity")
        groups[row["component_id"]].append(row)
    require(len(groups)==36 and len(rows)==216,"Require the exact36-component/216-input development panel")
    require(set(map(len,groups.values()))=={6},"Every component must retain all six native wordings")
    require(len({r["query_id"] for r in rows})==216,"Duplicate development input")
    require(count==6,"Precision probe is fixed to six components")
    ordered=sorted(groups,key=lambda c:(hashlib.sha256(f"{SELECTION_SALT}:{c}".encode()).hexdigest(),c))
    return ordered[:count]


def source_projection(row):
    return {name:row[name] for name in PROJECTION_FIELDS}


def shard_queries(query_ids):
    require(len(query_ids)==36 and len(set(query_ids))==36,"Need exactly36 distinct query identities")
    ordered=sorted(query_ids,key=lambda q:(hashlib.sha256(f"{SHARD_SALT}:{q}".encode()).hexdigest(),q))
    return [sorted(ordered[i::4]) for i in range(4)]


def encoded(value,jsonl=False):
    return ("".join(json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n" for row in value)
            if jsonl else json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode()


def write_exact(path,value,jsonl=False):
    content=encoded(value,jsonl)
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.exists() or path.read_bytes()==content,f"Refusing changed prepared artifact: {path}")
    if not path.exists():
        path.write_bytes(content)


def prepare(output):
    output=Path(output).resolve()
    sources=[ROOT/"results/adaptive_depth/development_inputs.jsonl",
             ROOT/"results/adaptive_depth/protocol.json",
             ROOT/"results/breadth_development/coverage/top100_manifest.jsonl",
             ROOT/"results/full_gallery/fullgallery_manifest.jsonl",Path(__file__).resolve()]
    source_hashes={str(path):sha(path) for path in sources}
    development=unique_rows(read_rows(sources[0])); public=unique_rows(read_rows(sources[2]))
    require(set(development)==set(public),"Development and gallery manifests have different query identities")
    components=select_components(list(development.values()))
    selected=[development[qid] for qid in sorted(development) if development[qid]["component_id"] in components]
    queries=[]; inputs=[]; projections=[]; wanted={}
    for row in selected:
        qid=row["query_id"]; original=public[qid]
        require(row["candidate_ids"]==original["candidate_ids"][:50],"Top50 candidate identities/order changed")
        require(len(row["candidate_ids"])==50 and len(set(row["candidate_ids"]))==50,"Require50 distinct candidates")
        for field in ("instruction","component_id","intent_id","reference_signature"):
            require(row[field]==original[field],f"Query metadata changed: {field}")
        require(set(row["positives"])==set(original["positives"])
                and set(row["negatives"])==set(original["negatives"]),"Public labels changed")
        require(set(row["positives"]) and not set(row["positives"])&set(row["negatives"]),"Missing or overlapping known labels")
        reference=str(Path(original["reference_image_path"]).resolve())
        candidate_images={cid:str(Path(original["candidate_images"][cid]).resolve()) for cid in row["candidate_ids"]}
        require(row["reference_signature"] not in row["candidate_ids"],"Reference must not appear in its candidate pool")
        metadata={key:row[key] for key in ("query_id","component_id","intent_id","reference_signature","instruction")}
        query={**metadata,"reference_image_path":reference,"candidate_ids":row["candidate_ids"],
               "candidate_images":candidate_images,"positives":sorted(set(row["positives"])),
               "negatives":sorted(set(row["negatives"])),"historical_original_scores":row["original_scores"]}
        require(len(query["historical_original_scores"])==50,"Incomplete historical context")
        queries.append(query); projections.append(source_projection(query))
        wanted[reference]=True
        for rank,cid in enumerate(row["candidate_ids"],1):
            candidate=candidate_images[cid]; wanted[candidate]=True
            inputs.append({**metadata,"judgment_id":f"{qid}:{rank:02d}","reference":reference,
                           "candidate":candidate,"candidate_id":cid,"retrieval_rank":rank})
    require(len(queries)==36 and len(inputs)==1800,"Incomplete selected probe")
    expected_images={}
    with sources[3].open() as stream:
        for line in stream:
            item=json.loads(line)
            path=str(Path(item["image_path"]).resolve())
            if path in wanted:
                require(item.get("decoded") is True,"Selected image is not decoded in frozen gallery")
                expected_images[path]=item
    require(set(expected_images)==set(wanted),"Selected images absent from frozen gallery")
    pins={}
    for path in sorted(wanted):
        p=Path(path); digest=sha(p)
        require(digest==expected_images[path]["sha256"],f"Actual gallery image bytes changed: {path}")
        with Image.open(p) as image:
            dimensions=list(image.size); image.verify()
        pins[path]={"sha256":digest,"bytes":p.stat().st_size,"dimensions":dimensions}
    require(all(sha(path)==digest for path,digest in source_hashes.items()),"Source changed during preparation")
    assignments=shard_queries([row["query_id"] for row in queries])
    shards=[]
    for index,qids in enumerate(assignments):
        directory=output/"shards"/f"shard_{index}"
        shards.append({"shard_id":index,"query_ids":qids,"query_count":9,"expected_judgments":450,
                       "inputs_path":str(directory/"inputs.jsonl"),"manifest_path":str(directory/"manifest.json"),
                       "cache_path":str(directory/"precision_scores.jsonl")})
    manifest={"schema_version":1,"study":"paired-readout-precision-probe-v1","split":"development",
              "selection_salt":SELECTION_SALT,"selection_rule":"first6 whole components by SHA256(salt+':'+component_id)",
              "selected_component_ids":components,"query_ids":[row["query_id"] for row in queries],
              "query_count":36,"component_count":6,"native_wordings_per_component":6,"candidate_count":50,
              "expected_judgments":1800,"new_neural_forwards_expected":1800,"readout_names":list(READOUTS),
              "shard_salt":SHARD_SALT,"queries_path":str(output/"queries.jsonl"),
              "inputs_path":str(output/"inputs.jsonl"),"shards":shards,"unique_actual_images":len(pins),
              "source_artifacts":[{"path":path,"sha256":digest} for path,digest in sorted(source_hashes.items())],
              "scope":"Small observed-development instrumentation probe. No untouched quality confirmation or measured efficiency claim."}
    write_exact(output/"queries.jsonl",queries,True)
    write_exact(output/"inputs.jsonl",inputs,True)
    write_exact(output/"query_projection.jsonl",projections,True)
    write_exact(output/"all_images.json",pins)
    write_exact(output/"manifest.json",manifest)
    shared=[{"path":str(output/name),"sha256":sha(output/name)}
            for name in ("manifest.json","inputs.jsonl","all_images.json","queries.jsonl")]
    for shard in shards:
        selected_inputs=[row for row in inputs if row["query_id"] in shard["query_ids"]]
        require(len(selected_inputs)==450,"Shard is not exactly9 complete queries")
        descriptor={**shard,"role":"precision-probe-shard","central_directory":str(output),"source_artifacts":shared}
        write_exact(Path(shard["manifest_path"]),descriptor)
        write_exact(Path(shard["inputs_path"]),selected_inputs,True)
    for name in ("logs","runtime_audit"):
        (output/name).mkdir(exist_ok=True)
    return {"status":"PASS","query_count":36,"component_count":6,"expected_judgments":1800,
            "selected_component_ids":components,"unique_actual_images":len(pins),"shards":4,
            "query_projection_path":str(output/"query_projection.jsonl"),"new_inference_performed":False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results/precision_probe")
    args=parser.parse_args()
    print(json.dumps(prepare(args.output),indent=2))


if __name__=="__main__":
    main()
