#!/usr/bin/env python3
"""Validate a completed local score cache and summarize measured inference cost."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from budgeted_cir import CachedQuery, normalized_binary_score, validate_cache


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def distribution(values: list[float]) -> dict:
    ordered = sorted(values)

    def quantile(p):
        pos = p * (len(ordered)-1)
        lo, hi = math.floor(pos), math.ceil(pos)
        return ordered[lo] + (ordered[hi]-ordered[lo]) * (pos-lo)

    return {"min": ordered[0], "mean": statistics.mean(ordered),
            "median": statistics.median(ordered), "p95": quantile(.95), "max": ordered[-1]}


def summarize(inputs: Path, cache: Path, evidence_label: str) -> dict:
    prepared = rows(inputs)
    expected = {(q["query_id"], candidate, view) for q in prepared
                for candidate in q["candidate_ids"] for view in range(3)}
    if len({q["query_id"] for q in prepared}) != len(prepared):
        raise ValueError("Prepared input IDs are duplicated")
    provenance = json.loads(cache.with_suffix(cache.suffix+".provenance.json").read_text())
    summary = json.loads(cache.with_suffix(cache.suffix+".summary.json").read_text())
    if provenance["configuration"]["input_sha256"] != hashlib.sha256(inputs.read_bytes()).hexdigest():
        raise ValueError("Prepared inputs differ from the scored run's frozen input hash")
    judgments = rows(cache.with_suffix(cache.suffix+".judgments.jsonl"))
    keyed = {}
    label_ids, scores, masses, token_counts, visual_tokens = set(), [], [], [], []
    for row in judgments:
        if row["run_fingerprint"] != provenance["run_fingerprint"]:
            raise ValueError("Judgment provenance differs from the frozen run")
        key = (row["query_id"], row["candidate_id"], row["view_index"])
        if key in keyed:
            raise ValueError("Duplicate successful judgment key")
        result = row["result"]
        expected_score = normalized_binary_score(result["true_logit"], result["false_logit"])
        if not math.isfinite(result["score"]) or not math.isclose(result["score"], expected_score, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("Saved probability differs from actual label-logit normalization")
        logprobs = [result["true_logprob"], result["false_logprob"]]
        if any(not math.isfinite(x) or x > 1e-6 for x in logprobs):
            raise ValueError("Invalid full-vocabulary answer-label log probability")
        mass = sum(math.exp(x) for x in logprobs)
        if not 0 < mass <= 1+1e-6:
            raise ValueError("Binary label probability mass lies outside (0,1]")
        ids = result["label_token_ids"]
        if set(ids) != {"True", "False"} or ids["True"] == ids["False"]:
            raise ValueError("Invalid answer-label token IDs")
        if result.get("top_logprobs_truncation") is not False:
            raise ValueError("Judgment does not establish direct full-vocabulary label access")
        label_ids.add((ids["True"], ids["False"]))
        scores.append(result["score"])
        masses.append(mass)
        token_counts.append(result["input_tokens"])
        for time, height, width in result["image_grid_thw"]:
            visual_tokens.append(time*height*width/4)  # Qwen checkpoint merge_size=2.
        keyed[key] = row
    if set(keyed) != expected:
        raise ValueError(f"Incomplete or extra judgments: missing={len(expected-set(keyed))}, extra={len(set(keyed)-expected)}")
    if len(label_ids) != 1:
        raise ValueError("Answer-label token IDs changed within a frozen run")
    cached = [CachedQuery.from_mapping(q) for q in rows(cache)]
    validate_cache(cached)
    if {q.query_id for q in cached} != {q["query_id"] for q in prepared}:
        raise ValueError("Complete replay cache does not match the intended input panel")
    for query in cached:
        for i, candidate in enumerate(query.candidate_ids):
            for view in range(3):
                if query.scores[i][view] != keyed[(query.query_id, candidate, view)]["result"]["score"]:
                    raise ValueError("Replay cache score is misaligned with its judgment key")
    batches = rows(cache.with_suffix(cache.suffix+".batches.jsonl"))
    if any(row["run_fingerprint"] != provenance["run_fingerprint"] for row in batches):
        raise ValueError("Batch timing provenance differs from this run")
    gpu_seconds = sum(row["gpu_forward_seconds"] for row in batches)
    preprocessing_seconds = sum(row["preprocessing_seconds"] for row in batches)
    timed_judgments = sum(row["batch_size"] for row in batches)
    allocated = max(row["peak_memory_allocated_bytes"] for row in batches)
    reserved = max(row["peak_memory_reserved_bytes"] for row in batches)
    true_id, false_id = next(iter(label_ids))
    return {"evidence_label": evidence_label,
            "cache_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
            "run_fingerprint": provenance["run_fingerprint"],
            "input_count": len(cached), "intent_count": len({q.intent_id for q in cached}),
            "reference_groups": len({q.reference_group for q in cached}),
            "expected_judgments": len(expected), "successful_unique_judgments": len(keyed),
            "finite_scores_and_exact_logit_normalization": True,
            "full_cache_journal_alignment": True,
            "answer_label_token_ids": {"True": true_id, "False": false_id},
            "binary_answer_label_mass": distribution(masses),
            "relevance_scores": distribution(scores), "input_tokens": distribution(token_counts),
            "visual_tokens_per_image_merge_size_2": distribution(visual_tokens),
            "batch_count": len(batches), "timed_judgments": timed_judgments,
            "all_judgments_have_batch_timings": timed_judgments == len(keyed),
            "gpu_forward_seconds": gpu_seconds, "preprocessing_seconds": preprocessing_seconds,
            "judgments_per_gpu_forward_second": timed_judgments/gpu_seconds,
            "judgments_per_preprocessing_plus_gpu_second": timed_judgments/(gpu_seconds+preprocessing_seconds),
            "driver_wall_seconds": summary["wall_seconds"],
            "judgments_per_driver_wall_second": summary.get("new_judgments",len(keyed))/summary["wall_seconds"],
            "batch_gpu_seconds": distribution([row["gpu_forward_seconds"] for row in batches]),
            "peak_allocated_bytes": allocated, "peak_allocated_gib": allocated/(1024**3),
            "peak_reserved_bytes": reserved, "peak_reserved_gib": reserved/(1024**3),
            "model_runtime": provenance["runtime"],
            "interpretation": "Inference mechanics and measured costs; rewrite meaning requires a separate audit. Accuracy and robustness require complete policy replay."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--evidence-label", required=True)
    args = parser.parse_args()
    result = summarize(args.inputs, args.cache, args.evidence_label)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
