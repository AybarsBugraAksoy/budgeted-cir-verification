#!/usr/bin/env python3
"""Audit top-20/50/100 coverage on cached DEVELOPMENT query embeddings.

No model inference is performed. Original top-20 identity/order must reproduce
exactly before expanded candidates are exported. Historical outputs are read
only; all audit outputs go into the new breadth-development directory.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time

# Avoid consuming a large login-node thread pool for a small development audit.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = Path("/leonardo_scratch/large/userexternal/aaksoy00/ee586/full_gallery/lincir")
KS = (20, 50, 100)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def dump_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-dir", type=Path, default=ROOT / "results/development_full/lincir")
    parser.add_argument("--queries", type=Path, default=ROOT / "results/development_full/queries.jsonl")
    parser.add_argument("--gallery", type=Path, default=ROOT / "results/full_gallery/full_gallery_manifest.jsonl")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=ROOT / "results/breadth_development/coverage")
    args = parser.parse_args()
    started = time.monotonic()

    old_manifest_path = args.retrieval_dir / "retrieval_manifest.jsonl"
    old_rankings_path = args.retrieval_dir / "retrieval.json"
    run_path = args.retrieval_dir / "retrieval_run.json"
    embeddings_path = args.retrieval_dir / "query_embeddings.npz"
    matrix_path = args.cache_dir / "gallery_embeddings.npy"
    signatures_path = args.cache_dir / "gallery_signatures.txt"
    old = read_jsonl(old_manifest_path)
    queries = read_jsonl(args.queries)
    if len(old) != 216 or len(queries) != 216:
        raise ValueError("Require the exact 216-input development panel")
    if any(q.get("split") != "development" for q in queries + old):
        raise ValueError("Only DEVELOPMENT queries are permitted")
    old_by_id = {q["query_id"]: q for q in old}
    query_by_id = {q["query_id"]: q for q in queries}
    if len(old_by_id) != 216 or set(old_by_id) != set(query_by_id):
        raise ValueError("Development query identity mismatch")
    families = defaultdict(list)
    for q in old:
        families[q["intent_id"]].append(q)
    if len(families) != 36 or any(len(qs) != 6 for qs in families.values()):
        raise ValueError("Require exactly 36 complete six-wording families")
    if len({q["reference_group"] for q in old}) != 36:
        raise ValueError("Development component count differs")

    run = json.loads(run_path.read_text())
    matrix_hash = sha256(matrix_path)
    if matrix_hash != run["embedding_cache"]["matrix_sha256"]:
        raise ValueError("Gallery embedding matrix has changed")
    if sha256(args.queries) != run["input_hashes"]["queries"]:
        raise ValueError("Original development queries have changed")
    if sha256(args.gallery) != run["input_hashes"]["gallery"]:
        raise ValueError("Original gallery manifest has changed")

    matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
    names = np.array(signatures_path.read_text().splitlines())
    if matrix.shape != (109598, 768) or len(names) != len(matrix):
        raise ValueError("Gallery matrix shape/signature mismatch")
    gallery_rows = read_jsonl(args.gallery)
    gallery = {r["signature"]: r for r in gallery_rows if r.get("decoded")}
    if names.tolist() != sorted(gallery):
        raise ValueError("Gallery signature order differs from original encoding")
    gallery_indices = {str(name): i for i, name in enumerate(names)}
    qvectors = np.load(embeddings_path, allow_pickle=False)
    ids = qvectors["query_ids"].tolist()
    vectors = qvectors["embeddings"]
    if len(ids) != 216 or set(ids) != set(old_by_id) or vectors.shape != (216, 768):
        raise ValueError("Query embedding identity/shape mismatch")
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Invalid cached normalized query embeddings")
    old_rankings = json.loads(old_rankings_path.read_text())

    expanded = []
    query_metrics = []
    maximum_score_difference = 0.0
    reference_exclusions = 0
    for query_id, vector in zip(ids, vectors):
        row = old_by_id[query_id]
        source = query_by_id[query_id]
        if row["instruction"] != source["instruction"] or row["reference_signature"] != source["reference_signature"]:
            raise ValueError("Cached input differs from original development query")
        scores = matrix @ vector
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite similarity")
        reference_index = gallery_indices[row["reference_signature"]]
        scores[reference_index] = -np.inf
        reference_exclusions += 1
        # Same tie rule as the original GPU run: ascending image signature.
        order = np.lexsort((names, -scores))[:max(KS)]
        candidates = names[order].tolist()
        expected = old_rankings[query_id]["retrieved_items"]
        if candidates[:20] != expected or expected != row["candidate_ids"]:
            raise ValueError(f"Top-20 order does not reproduce for {query_id}; use matching GPU arithmetic before expansion")
        for candidate, old_score in zip(expected, old_rankings[query_id]["cosine_scores"]):
            maximum_score_difference = max(maximum_score_difference, abs(float(scores[gallery_indices[candidate]]) - old_score))
        if len(set(candidates)) != 100 or row["reference_signature"] in candidates:
            raise ValueError("Invalid expanded shortlist")
        positives = set(row["positives"])
        negatives = set(row["negatives"])
        if not positives or positives & negatives or not positives.issubset(gallery):
            raise ValueError("Unexpected labels/availability for development input")
        record = dict(row)
        record.update(
            component_id=row["reference_group"],
            candidate_ids=candidates,
            candidate_images={s: gallery[s]["image_path"] for s in candidates},
            retrieval_scores=[float(scores[i]) for i in order],
            candidate_count=100,
            expanded_from_original_top20=True,
            top20_identity_order_reproduced_exactly=True,
            expansion_arithmetic="float32 NumPy CPU matrix-vector product; unchanged cached embeddings",
        )
        expanded.append(record)
        for k in KS:
            count = len(set(candidates[:k]) & positives)
            query_metrics.append({
                "query_id": query_id,
                "intent_id": row["intent_id"],
                "component_id": row["reference_group"],
                "k": k,
                "known_positive_count": len(positives),
                "shortlist_known_positive_count": count,
                "positive_hit": float(count > 0),
                "known_positive_recall": count / len(positives),
                "positive_first_ap10_ceiling": min(10, count) / min(10, len(positives)),
            })
    expanded.sort(key=lambda q: q["query_id"])
    query_metrics.sort(key=lambda q: (q["k"], q["query_id"]))

    grouped = defaultdict(list)
    for row in query_metrics:
        grouped[(row["k"], row["intent_id"])].append(row)
    family_metrics = []
    for (k, intent), rows in sorted(grouped.items()):
        if len(rows) != 6 or len({r["component_id"] for r in rows}) != 1:
            raise ValueError("Broken family grouping")
        family_metrics.append({
            "k": k,
            "intent_id": intent,
            "component_id": rows[0]["component_id"],
            "inputs": 6,
            "mean_positive_hit": float(np.mean([r["positive_hit"] for r in rows])),
            "mean_known_positive_recall": float(np.mean([r["known_positive_recall"] for r in rows])),
            "mean_ap10_ceiling": float(np.mean([r["positive_first_ap10_ceiling"] for r in rows])),
            "worst_wording_ap10_ceiling": min(r["positive_first_ap10_ceiling"] for r in rows),
            "zero_positive_inputs": sum(r["shortlist_known_positive_count"] == 0 for r in rows),
        })

    by_k = {}
    for k in KS:
        rows = [r for r in family_metrics if r["k"] == k]
        by_k[str(k)] = {
            "positive_hit": float(np.mean([r["mean_positive_hit"] for r in rows])),
            "known_positive_recall": float(np.mean([r["mean_known_positive_recall"] for r in rows])),
            "mean_ap10_ceiling": float(np.mean([r["mean_ap10_ceiling"] for r in rows])),
            "worst_wording_ap10_ceiling": float(np.mean([r["worst_wording_ap10_ceiling"] for r in rows])),
            "zero_positive_inputs": sum(r["zero_positive_inputs"] for r in rows),
            "families_with_at_least_one_zero_positive_input": sum(r["zero_positive_inputs"] > 0 for r in rows),
        }
    original_metrics = json.loads((args.retrieval_dir / "retrieval_metrics.json").read_text())
    for new_key, old_key in (
        ("positive_hit", "positive_hit20"),
        ("known_positive_recall", "positive_recall20"),
        ("mean_ap10_ceiling", "mean_ap10_ceiling"),
        ("worst_wording_ap10_ceiling", "worst_wording_ap10_ceiling"),
    ):
        if abs(by_k["20"][new_key] - original_metrics[old_key]) > 1e-12:
            raise ValueError("Top-20 coverage does not reproduce original metric")

    transitions = {}
    metrics_by_key = {(r["query_id"], r["k"]): r for r in query_metrics}
    families_by_key = {(r["intent_id"], r["k"]): r for r in family_metrics}
    for baseline, bigger in ((20, 50), (50, 100), (20, 100)):
        deltas = [
            metrics_by_key[(qid, bigger)]["shortlist_known_positive_count"]
            - metrics_by_key[(qid, baseline)]["shortlist_known_positive_count"]
            for qid in ids
        ]
        transitions[f"{baseline}_to_{bigger}"] = {
            "inputs_with_additional_known_positives": sum(delta > 0 for delta in deltas),
            "newly_nonzero_positive_inputs": sum(
                metrics_by_key[(qid, baseline)]["positive_hit"] == 0
                and metrics_by_key[(qid, bigger)]["positive_hit"] == 1
                for qid in ids
            ),
            "families_with_mean_ap_ceiling_gain": sum(
                families_by_key[(intent, bigger)]["mean_ap10_ceiling"]
                > families_by_key[(intent, baseline)]["mean_ap10_ceiling"] + 1e-12
                for intent in families
            ),
            "families_with_worst_wording_ap_ceiling_gain": sum(
                families_by_key[(intent, bigger)]["worst_wording_ap10_ceiling"]
                > families_by_key[(intent, baseline)]["worst_wording_ap10_ceiling"] + 1e-12
                for intent in families
            ),
            "mean_ap10_ceiling_gain_pp": 100 * (by_k[str(bigger)]["mean_ap10_ceiling"] - by_k[str(baseline)]["mean_ap10_ceiling"]),
            "worst_wording_ap10_ceiling_gain_pp": 100 * (by_k[str(bigger)]["worst_wording_ap10_ceiling"] - by_k[str(baseline)]["worst_wording_ap10_ceiling"]),
        }

    args.output.mkdir(parents=True, exist_ok=True)
    expanded_path = args.output / "top100_manifest.jsonl"
    expanded_path.write_text("".join(json.dumps(q, ensure_ascii=False, allow_nan=False) + "\n" for q in expanded))
    write_csv(args.output / "per_query_coverage.csv", query_metrics)
    write_csv(args.output / "per_family_coverage.csv", family_metrics)
    summary = {
        "study": "Cached frozen LinCIR candidate-breadth coverage, DEVELOPMENT ONLY",
        "n_inputs": 216, "n_families": 36, "n_components": 36,
        "gallery_images": 109598, "heldout_inputs_used": False,
        "model_inference_performed": False,
        "top20_exact_identity_order_matches": 216,
        "top20_reference_exclusions": reference_exclusions,
        "maximum_top20_cpu_vs_original_gpu_cosine_difference": maximum_score_difference,
        "top20_original_metrics_reproduced": True,
        "units": "Fractions on 0-1 scale except explicit _pp fields; all 36 families equally weighted",
        "by_k": by_k, "transitions": transitions,
        "inputs": {
            "script": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__))},
            "original_manifest": {"path": str(old_manifest_path), "sha256": sha256(old_manifest_path)},
            "original_rankings": {"path": str(old_rankings_path), "sha256": sha256(old_rankings_path)},
            "original_retrieval_run": {"path": str(run_path), "sha256": sha256(run_path)},
            "queries": {"path": str(args.queries), "sha256": sha256(args.queries)},
            "query_embeddings": {"path": str(embeddings_path), "sha256": sha256(embeddings_path)},
            "gallery_manifest": {"path": str(args.gallery), "sha256": sha256(args.gallery)},
            "gallery_embeddings": {"path": str(matrix_path), "sha256": matrix_hash},
            "gallery_signatures": {"path": str(signatures_path), "sha256": sha256(signatures_path)},
        },
        "outputs": {"top100_manifest": {"path": str(expanded_path), "sha256": sha256(expanded_path)}},
        "arithmetic": "NumPy float32 CPU GEMV, lexical signature tie-break, original reference excluded; serial BLAS thread",
        "python": platform.python_version(), "numpy": np.__version__,
        "elapsed_seconds": time.monotonic() - started,
        "limitations": [
            "Exploratory development metadata cohort and public incomplete labels; no new held-out inference.",
            "A larger pool mechanically preserves or raises its ideal ceiling; actual verifier AP can decrease.",
            "Exact top20 orders reproduce; new ranks21:100 use CPU arithmetic and are not bitwise GPU score reproductions.",
            "No images or labels were independently human certified.",
        ],
    }
    dump_json(args.output / "coverage_summary.json", summary)
    lines = [
        "# Development candidate-breadth coverage audit", "",
        "Computed from unchanged cached LinCIR/CLIP embeddings; no model inference and no held-out inputs.",
        "All **216 original top-20 identity/order lists reproduce exactly**. Maximum CPU/GPU top-20 cosine difference is "
        f"{maximum_score_difference:.3g}; original top-20 coverage metrics reproduce to 1e-12.", "",
        "| Pool | Hit | Known-positive recall | Mean AP@10 ceiling | Worst-wording AP@10 ceiling | Zero-positive inputs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in KS:
        s = by_k[str(k)]
        lines.append(f"| {k} | {100*s['positive_hit']:.3f}% | {100*s['known_positive_recall']:.3f}% | {100*s['mean_ap10_ceiling']:.3f}% | {100*s['worst_wording_ap10_ceiling']:.3f}% | {s['zero_positive_inputs']}/216 |")
    lines += ["", "Mean metrics first average the six wording inputs within a family, then average 36 families equally. Worst-wording ceiling averages each family's minimum. Public positives remain in denominators; zero-positive pools are retained.", ""]
    for name, change in transitions.items():
        lines.append(f"- {name.replace('_to_', '→')}: {change['inputs_with_additional_known_positives']}/216 inputs gain known positives; {change['newly_nonzero_positive_inputs']} previously empty pools gain a positive. Mean ceiling +{change['mean_ap10_ceiling_gain_pp']:.3f} pp; worst-wording ceiling +{change['worst_wording_ap10_ceiling_gain_pp']:.3f} pp. Mean ceiling rises in {change['families_with_mean_ap_ceiling_gain']}/36 families, worst-wording ceiling in {change['families_with_worst_wording_ap_ceiling_gain']}/36.")
    lines += ["", "**Interpretation:** these are label-based headroom diagnostics, not measured broader-pool verifier gains. More candidates may introduce false positives and lower actual AP. The new original50 model comparison must test whether the available headroom becomes usable ranking quality.", "", "Expanded candidate records: `top100_manifest.jsonl`; detailed denominators: `per_query_coverage.csv` and `per_family_coverage.csv`; hashes and arithmetic: `coverage_summary.json`."]
    (args.output / "coverage_results.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"by_k": by_k, "transitions": transitions, "expanded_manifest": str(expanded_path), "elapsed_seconds": summary["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
