"""Independent source, execution-profile and durable-ledger precision guard.

No primary preparation, collection, scorer or analysis module is imported.
The companion main auditor checks actual tensor arithmetic and rankings.
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from PIL import Image

MODEL_ID="Qwen/Qwen2.5-VL-7B-Instruct"
REVISION="cc594898137f460bfe9f0759e9844b3ce807cfb5"
READOUTS=["full_bf16","two_row_bf16","two_row_fp32"]
REDUCTION_POLICY="Observe and preserve original runtime setting; do not force a different upstream reduction mode"


def require(condition,message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                     separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def indexed(records):
    result={r["query_id"]:r for r in records}
    require(len(result)==len(records),"Duplicate source query")
    return result


def resolved(root,path):
    path=Path(path)
    return (path if path.is_absolute() else Path(root)/path).resolve()


def prompt_constant(path):
    """Read the literal original system prompt without importing its module."""
    matches=[]
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="SYSTEM_PROMPT" for t in node.targets):
            matches.append(ast.literal_eval(node.value))
    require(len(matches)==1 and isinstance(matches[0],str),"Original system-prompt constant unavailable")
    return matches[0]


def expected_query(source,metadata):
    for field in ("query_id","component_id","intent_id","reference_signature","instruction"):
        require(source[field]==metadata[field],"DEV/public source metadata mismatch: "+field)
    ids=source["candidate_ids"]
    require(len(ids)==len(set(ids))==50 and ids==metadata["candidate_ids"][:50],"Source candidate prefix changed")
    require(source["reference_signature"] not in ids,"Reference included in candidate pool")
    for field in ("positives","negatives"):
        require(set(source[field])==set(metadata[field]),"Public/source known-label mismatch")
    require(source["positives"] and not set(source["positives"])&set(source["negatives"]),"Missing/overlapping known labels")
    require(len(source["original_scores"])==50,"Historical score vector incomplete")
    return {**{field:source[field] for field in ("query_id","component_id","intent_id","reference_signature","instruction")},
            "reference_image_path":str(Path(metadata["reference_image_path"]).resolve()),
            "candidate_ids":list(ids),
            "candidate_images":{cid:str(Path(metadata["candidate_images"][cid]).resolve()) for cid in ids},
            "positives":sorted(set(source["positives"])),"negatives":sorted(set(source["negatives"])),
            "historical_original_scores":list(source["original_scores"])}


def expected_contexts(query):
    base={field:query[field] for field in ("query_id","component_id","intent_id","reference_signature","instruction")}
    return [{**base,"judgment_id":f"{query['query_id']}:{rank:02d}",
             "reference":query["reference_image_path"],"candidate":query["candidate_images"][cid],
             "candidate_id":cid,"retrieval_rank":rank} for rank,cid in enumerate(query["candidate_ids"],1)]


def expected_configuration(root,directory,shard,planned,pins,protocol_digest,integrity):
    root=Path(root); directory=Path(directory)
    wanted=sorted({row[field] for row in planned for field in ("reference","candidate")})
    return {"model_id":MODEL_ID,"model_revision":REVISION,"model_path":str(Path(integrity["model_path"]).resolve()),
            "dtype":"bfloat16","attention_implementation":"sdpa","seed":586,
            "min_pixels":200704,"max_pixels":401408,"batch_size":1,"max_input_tokens":8192,
            "readout_names":READOUTS,"readouts_per_upstream_forward":3,
            "protocol_sha256":protocol_digest,"manifest_sha256":sha(shard["manifest_path"]),
            "inputs_sha256":sha(shard["inputs_path"]),"model_integrity_sha256":sha(directory/"model_integrity.json"),
            "collector_sha256":sha(root/"scripts/run_precision_probe.py"),
            "scorer_sha256":sha(root/"src/paired_precision_verifier.py"),
            "frozen_loader_sha256":sha(root/"scripts/run_local_verifier.py"),
            "packages":{"torch":"2.5.1+cu121","transformers":"4.57.3","Pillow":"13.0.0"},
            "system_prompt":prompt_constant(root/"scripts/run_local_verifier.py"),
            "shard_id":shard["shard_id"],"images":{path:pins[path] for path in wanted},
            "query_count":9,"expected_judgments":450,"bf16_reduction_policy":REDUCTION_POLICY}


def verify_configuration(provenance,expected):
    require(provenance["configuration"]==expected,"Recorded execution configuration differs from independent source reconstruction")
    run=canonical(expected)
    require(provenance["run_fingerprint"]==run,"Configuration/run fingerprint mismatch")
    runtime=provenance["runtime"]
    require(isinstance(runtime.get("bf16_reduced_precision_reduction"),bool),"Missing observed BF16 reduction mode")
    require(runtime.get("tf32_allowed") is False,"Runtime allows TF32")
    require(runtime.get("float32_matmul_precision") in {"highest","high","medium"},"Missing float32 matmul mode")
    return run,runtime


def finite_nonnegative(value,name):
    require(not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value) and value>=0,
            "Invalid measured runtime/count: "+name)


def verify_process_ledger(events,records,run,runtime):
    active=None; starts={}; loaded={}; terminals={}; counts=Counter(); previous_completed=0
    for event in events:
        require(event["run_fingerprint"]==run,"Process-ledger run changed")
        pid=event["process_id"]; kind=event["event"]
        if kind=="start":
            require(active is None and pid not in starts,"Overlapping or duplicate worker process")
            require(event["already_complete"]==previous_completed and event["pending"]==450-previous_completed,
                    "Resume ledger does not begin at the durable prefix")
            active=pid; starts[pid]=event
        elif kind=="model_loaded":
            require(active==pid and pid not in loaded,"Model-loaded event lacks a unique active start")
            stable=lambda values:{key:value for key,value in values.items() if key!="model_load_seconds"}
            require(stable(event["runtime"])==stable(runtime),"Loaded model execution profile changed within collection")
            if "model_load_seconds" in event["runtime"]:
                finite_nonnegative(event["runtime"]["model_load_seconds"],"model load")
            loaded[pid]=event
        elif kind in {"complete","failed"}:
            require(active==pid and pid not in terminals,"Terminal event lacks an active start")
            finite_nonnegative(event["wall_seconds"],"process wall")
            terminals[pid]=event; active=None
            # A failed process can leave a durable prefix. Its exact length is
            # reconstructed from the journal below, not guessed from walltime.
            previous_completed=starts[pid]["already_complete"]+sum(r["batch_stats"]["process_id"]==pid for r in records)
        else:
            raise ValueError("Unknown physical process event")
    require(active is None and starts and set(starts)==set(terminals),"Unclosed physical process")
    for offset,record in enumerate(records):
        stats=record["batch_stats"]; pid=stats["process_id"]
        require(pid in loaded and pid in starts and stats["batch_offset"]==offset,"Observation lacks loaded process/global offset")
        counts[pid]+=1
    for pid,start in starts.items():
        count=counts[pid]
        offsets=[i for i,r in enumerate(records) if r["batch_stats"]["process_id"]==pid]
        require(offsets==list(range(start["already_complete"],start["already_complete"]+count)),"Process observations are not a contiguous prefix")
        if terminals[pid]["event"]=="complete":
            require(terminals[pid]["new_upstream_forwards"]==count,"Completed process forward count changed")
    require(previous_completed==len(records)==450 and list(terminals.values())[-1]["event"]=="complete",
            "Final physical process did not complete all planned observations")
    return len(starts),sum(event["event"]=="failed" for event in terminals.values())


def audit_contract(directory,root):
    directory=Path(directory).resolve(); root=Path(root).resolve()
    protocol_path=directory/"protocol.json"; digest=sha(protocol_path)
    require(protocol_path.with_suffix(".sha256").read_text().split()[0]==digest,"Protocol sidecar changed")
    protocol=read(protocol_path)
    bound=set()
    for artifact in protocol["source_artifacts"]:
        path=resolved(root,artifact["path"])
        require(path not in bound and sha(path)==artifact["sha256"],"Frozen artifact changed or duplicated")
        bound.add(path)
    require(Path(__file__).resolve() in bound,"Independent structural auditor not frozen before collection")
    development=indexed(rows(root/"results/adaptive_depth/development_inputs.jsonl"))
    metadata=indexed(rows(root/"results/breadth_development/coverage/top100_manifest.jsonl"))
    require(set(development)==set(metadata) and len(development)==216,"Original DEV source query cohort changed")
    components=sorted({r["component_id"] for r in development.values()},
                      key=lambda c:(hashlib.sha256(f"precision-probe-components-v1:{c}".encode()).hexdigest(),c))[:6]
    selected=sorted(qid for qid,row in development.items() if row["component_id"] in components)
    expected_queries=[expected_query(development[qid],metadata[qid]) for qid in selected]
    require(len(expected_queries)==36 and set(Counter(q["component_id"] for q in expected_queries).values())=={6},"Incomplete whole-component selection")
    require(rows(directory/"queries.jsonl")==expected_queries,"Prepared query metadata differs from original source")
    expected_inputs=[context for query in expected_queries for context in expected_contexts(query)]
    require(rows(directory/"inputs.jsonl")==expected_inputs,"Prepared1800 judgments differ from original source")
    projected=[{field:q[field] for field in ("query_id","component_id","reference_signature","reference_image_path","instruction")} for q in expected_queries]
    require(rows(directory/"query_projection.jsonl")==projected,"Source-only projection changed or leaked extra fields")
    manifest=read(directory/"manifest.json"); integrity=read(directory/"model_integrity.json"); pins=read(directory/"all_images.json")
    require(manifest["selected_component_ids"]==components and manifest["query_ids"]==selected
            and manifest["query_count"]==36 and manifest["expected_judgments"]==1800,"Central manifest selection changed")
    require(integrity["status"]=="PASS" and integrity["model"]==MODEL_ID and integrity["revision"]==REVISION,"Model integrity profile changed")
    wanted={r[field] for r in expected_inputs for field in ("reference","candidate")}
    require(set(pins)==wanted,"Actual image-pin set differs from source images")
    for path,pin in pins.items():
        require(Path(path).stat().st_size==pin["bytes"] and sha(path)==pin["sha256"],"Actual source image bytes changed")
        with Image.open(path) as image:
            require(list(image.size)==pin["dimensions"],"Actual image dimensions changed")
            image.verify()
    ordered=sorted(selected,key=lambda q:(hashlib.sha256(f"precision-probe-shards-v1:{q}".encode()).hexdigest(),q))
    assignments=[sorted(ordered[i::4]) for i in range(4)]
    require(len(manifest["shards"])==4,"Wrong number of physical shards")
    profile_hashes=[]; head_hashes=set(); process_count=0; failed_process_count=0
    for number,shard in enumerate(manifest["shards"]):
        require(shard["shard_id"]==number and shard["query_ids"]==assignments[number],"Physical query sharding changed")
        planned=[r for r in expected_inputs if r["query_id"] in assignments[number]]
        require(rows(shard["inputs_path"])==planned and len(planned)==450,"Physical shard planned inputs differ")
        descriptor=read(shard["manifest_path"])
        require(all(descriptor[k]==v for k,v in shard.items()) and resolved(root,descriptor["central_directory"])==directory,
                "Shard descriptor/source assignment changed")
        cache=Path(shard["cache_path"])
        records=rows(cache)
        require(len(records)==450 and records==rows(str(cache)+".judgments.jsonl"),"Cache and durable journal differ or are incomplete")
        require(rows(str(cache)+".batches.jsonl")==[r["batch_stats"] for r in records],"Actual batch ledger differs")
        provenance=read(str(cache)+".provenance.json")
        configuration=expected_configuration(root,directory,shard,planned,pins,digest,integrity)
        run,runtime=verify_configuration(provenance,configuration); profile_hashes.append(run)
        header_path=Path(str(cache)+".head_weights.json"); header=read(header_path); weights=header["head_weights"]
        require(header["schema"]=="precision-head-weights-v1" and header["run_fingerprint"]==run
                and header["model_id"]==MODEL_ID and header["model_revision"]==REVISION and weights["bias"] is None,
                "Selected head artifact profile changed")
        require(provenance["head_weights_artifact_sha256"]==sha(header_path),"Provenance no longer binds actual head artifact")
        head_hashes.add(weights["rows"]["sha256"])
        for offset,(record,source) in enumerate(zip(records,planned)):
            require(set(record)==set(source)|{"run_fingerprint","input_fingerprint","result","batch_stats"},"Unexpected observation fields")
            require(all(record[k]==v for k,v in source.items()) and record["input_fingerprint"]==canonical(source)
                    and record["run_fingerprint"]==run,"Observation source/run fingerprints changed")
            result=record["result"]; stats=record["batch_stats"]
            require(result["weight_rows_sha256"]==weights["rows"]["sha256"] and result["label_token_ids"]==weights["label_token_ids"],"Observation used different head weights/token rows")
            require(result["bf16_reduced_precision_reduction"] is runtime["bf16_reduced_precision_reduction"]
                    and result["bf16_reduced_precision_reduction_unchanged"] is True,"BF16 reduction mode changed between paired readouts")
            require(stats["batch_offset"]==offset and stats["upstream_forward_count"]==1 and stats["readout_count"]==3,"Physical counts or input offset changed")
            require(isinstance(result["input_tokens"],int) and not isinstance(result["input_tokens"],bool)
                    and 0<result["input_tokens"]<=8192,"Observed input token limit violated")
            grids=result["image_grid_thw"]
            require(isinstance(grids,list) and len(grids)==2 and all(isinstance(g,list) and len(g)==3
                    and all(isinstance(x,int) and not isinstance(x,bool) and x>0 for x in g) for g in grids),"Observed two-image grids invalid")
            for field in ("preprocessing_seconds","instrumented_upstream_forward_seconds","two_row_bf16_seconds",
                          "two_row_fp32_seconds","paired_forward_and_evidence_seconds","total_scorer_wall_seconds",
                          "peak_memory_allocated_bytes","peak_memory_reserved_bytes"):
                finite_nonnegative(stats[field],field)
        count,failed=verify_process_ledger(rows(str(cache)+".processes.jsonl"),records,run,runtime)
        process_count+=count; failed_process_count+=failed
        summary=read(str(cache)+".summary.json")
        require(summary["event"]=="complete" and summary["actual_upstream_forwards"]==450 and summary["expected"]==450
                and summary["paired_readouts"]==1350 and summary["actual_image_presentations"]==900
                and summary["run_fingerprint"]==run and summary["head_weights_artifact_sha256"]==sha(header_path)
                and summary["model_runtime"]==runtime,"Final collection summary/profile/count differs")
        finite_nonnegative(summary["wall_seconds"],"summary wall")
    require(len(set(profile_hashes))==4 and len(head_hashes)==1,"Cross-shard run/head identities inconsistent")
    return {"status":"PASS","original_sources_and_all1800_planned_judgments_reconstructed":True,
            "all_recorded_run_configurations_and_fingerprints_verified":True,
            "all_cache_journal_batch_and_loaded_process_ledgers_verified":True,
            "actual_image_bytes_verified":True,"source_only_projection_verified":True,
            "physical_process_count":process_count,"failed_physical_process_count":failed_process_count,
            "queries":36,"components":6,"observations":1800,"unique_actual_images":len(pins)}
