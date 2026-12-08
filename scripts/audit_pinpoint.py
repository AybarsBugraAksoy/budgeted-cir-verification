#!/usr/bin/env python3
"""Audit PinPoint metadata without relabeling images or restoring old signatures.

The strict cohort is an automatically screened diagnostic cohort, not a
semantically validated benchmark. Historical metadata is used only to exclude
changed references and prevent leakage, never to overwrite current data.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import subprocess

import pandas as pd

OLD_COMMIT = "1dd9d69069f83474be67896139e1763e04bdd414"
COLLAPSED_SIGNATURE = "391a1672ebd6c82b9926ef9980e96d84"
SIGNATURE_RE = re.compile(r"[a-f0-9]{32}\Z")


def valid_signature(value):
    return isinstance(value, str) and bool(SIGNATURE_RE.fullmatch(value))


def canonical(values):
    return tuple(sorted({x for x in values if valid_signature(x)}))


def ref2(row):
    x = row.get("query_image_signature2")
    return x if valid_signature(x) else None


def family_key(row):
    return (row["query_image_signature"], ref2(row),
            canonical(row["positive_candidates"]),
            canonical(row["negative_candidates"]))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def summarize_counter(values):
    return {str(k): v for k, v in sorted(Counter(values).items())}


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def fetch_image(signature, image_dir):
    """Fetch a small audit sample, retaining hashes and actual HTTP failures."""
    import requests
    from PIL import Image

    url = (f"https://i.pinimg.com/736x/{signature[:2]}/{signature[2:4]}/"
           f"{signature[4:6]}/{signature}.jpg")
    record = {"signature": signature, "url": url}
    try:
        response = requests.get(url, timeout=20)
        record.update(http_status=response.status_code, bytes=len(response.content))
        response.raise_for_status()
        im = Image.open(io.BytesIO(response.content))
        im.load()
        record.update(decoded=True, width=im.width, height=im.height,
                      sha256=hashlib.sha256(response.content).hexdigest())
        (image_dir / (signature + ".jpg")).write_bytes(response.content)
    except Exception as exc:
        record.update(decoded=False, error=str(exc))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("external/pinpoint-dataset"))
    parser.add_argument("--out", type=Path, default=Path("results/data_audit"))
    parser.add_argument("--image-sample", type=int, default=12)
    args = parser.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw = (repo / "pinpoint_licensed.parquet").read_bytes()
    old_raw = subprocess.check_output(
        ["git", "show", OLD_COMMIT + ":pinpoint_metadata.parquet"], cwd=repo)
    current = pd.read_parquet(io.BytesIO(raw)).to_dict("records")
    old = pd.read_parquet(io.BytesIO(old_raw)).to_dict("records")
    old_by_id = {r["query_id"]: r for r in old}
    current_by_id = {r["query_id"]: r for r in current}
    gallery_list = (repo / "index_signatures.txt").read_text().splitlines()
    gallery = set(gallery_list)
    cur_groups, old_groups = defaultdict(list), defaultdict(list)
    for r in current:
        cur_groups[family_key(r)].append(r)
    for r in old:
        old_groups[family_key(r)].append(r)
    forward, reverse = defaultdict(set), defaultdict(set)
    uf = UnionFind()
    comparison = []
    for r in current:
        o = old_by_id.get(r["query_id"])
        if o is None:
            continue
        cr, hr = r["query_image_signature"], o["query_image_signature"]
        forward[hr].add(cr)
        reverse[cr].add(hr)
        if valid_signature(cr) and valid_signature(hr):
            uf.union(cr, hr)
        comparison.append({"query_id": r["query_id"], "old_ref": hr, "current_ref": cr,
                           "changed_ref": hr != cr,
                           "instruction_unchanged": r["instruction"] == o["instruction"],
                           "positive_set_unchanged": canonical(r["positive_candidates"]) == canonical(o["positive_candidates"]),
                           "negative_set_unchanged": canonical(r["negative_candidates"]) == canonical(o["negative_candidates"])})

    # Include every historical/current first-reference relationship, even excluded
    # rows, to ensure fragments of one reference cannot cross the split.
    members = defaultdict(set)
    for sig in list(uf.parent):
        members[uf.find(sig)].add(sig)
    component_ids = {s: "refc_" + digest(sorted(ss))[:16]
                     for ss in members.values() for s in ss}
    row_reasons = {}
    screening_order = ["not_single_reference", "invalid_reference", "reference_changed",
                       "positive_negative_conflict", "invalid_positive",
                       "positive_not_in_gallery", "no_valid_positive",
                       "not_complete_six_current", "not_complete_six_historical",
                       "family_reference_changed", "family_label_conflict"]
    for r in current:
        qid, reasons = r["query_id"], []
        o = old_by_id.get(qid)
        if ref2(r) is not None or (o and ref2(o) is not None):
            reasons.append("not_single_reference")
        if not valid_signature(r["query_image_signature"]):
            reasons.append("invalid_reference")
        if not o or r["query_image_signature"] != o["query_image_signature"] or ref2(r) != ref2(o):
            reasons.append("reference_changed")
        positives, negatives = canonical(r["positive_candidates"]), canonical(r["negative_candidates"])
        if set(positives) & set(negatives):
            reasons.append("positive_negative_conflict")
        if any(not valid_signature(x) for x in r["positive_candidates"]):
            reasons.append("invalid_positive")
        if set(positives) - gallery:
            reasons.append("positive_not_in_gallery")
        if not positives:
            reasons.append("no_valid_positive")
        family = cur_groups[family_key(r)]
        if len(family) != 6 or len({x["instruction"].strip() for x in family}) != 6:
            reasons.append("not_complete_six_current")
        old_family = old_groups.get(family_key(o), []) if o else []
        if len(old_family) != 6 or {x["query_id"] for x in family} != {x["query_id"] for x in old_family}:
            reasons.append("not_complete_six_historical")
        # Exclude an entire family if any member changed its image or has a
        # positive/negative contradiction. Families must remain intact.
        if any(x["query_id"] not in old_by_id or
               x["query_image_signature"] != old_by_id[x["query_id"]]["query_image_signature"] or
               ref2(x) != ref2(old_by_id[x["query_id"]]) for x in family):
            reasons.append("family_reference_changed")
        if any(set(canonical(x["positive_candidates"])) & set(canonical(x["negative_candidates"])) for x in family):
            reasons.append("family_label_conflict")
        row_reasons[qid] = reasons

    # Deterministic component assignment, independent of ranking scores/labels.
    # The seed string is part of the public protocol; hash threshold is exactly .2.
    def split_for(component):
        h = hashlib.sha256(("eee586-group12-v1:" + component).encode()).digest()
        return "development" if int.from_bytes(h[:8], "big") / 2**64 < .2 else "heldout"

    manifest = []
    for r in current:
        qid = r["query_id"]
        cid = component_ids.get(r["query_image_signature"], "refc_" + digest(r["query_image_signature"])[:16])
        manifest.append({"query_id": qid, "normalized_query_id": qid.removeprefix("query_").zfill(5),
                         "intent_id": "mf_" + digest(family_key(r))[:16],
                         "reference_signature": r["query_image_signature"],
                         "component_id": cid, "split": split_for(cid),
                         "eligible": not row_reasons[qid], "exclusions": row_reasons[qid],
                         "family_size": len(cur_groups[family_key(r)]),
                         "instruction": r["instruction"],
                         "positive_candidates": list(canonical(r["positive_candidates"])),
                         "negative_candidates": list(canonical(r["negative_candidates"]))})
    with (out / "strict_manifest.jsonl").open("w") as f:
        for r in manifest:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    eligible = [r for r in manifest if r["eligible"]]
    remaining = set(r["query_id"] for r in current)
    waterfall = []
    for reason in screening_order:
        excluded = {qid for qid in remaining if reason in row_reasons[qid]}
        remaining -= excluded
        waterfall.append({"criterion": reason, "newly_excluded_rows": len(excluded),
                          "remaining_rows": len(remaining)})

    def candidate_stats(column):
        values = [r[column] for r in current]
        invalid = [x for xs in values for x in xs if not valid_signature(x)]
        return {"raw_entries": sum(map(len, values)),
                "valid_entries": sum(sum(valid_signature(x) for x in xs) for xs in values),
                "unique_within_row_entries": sum(len(canonical(xs)) for xs in values),
                "rows_with_duplicates": sum(len([x for x in xs if valid_signature(x)]) > len(canonical(xs)) for xs in values),
                "rows_with_invalid_entries": sum(any(not valid_signature(x) for x in xs) for xs in values),
                "invalid_entry_count": len(invalid),
                "invalid_entry_types": dict(Counter(type(x).__name__ + ":" + str(x) for x in invalid)),
                "rows_with_outside_gallery": sum(bool(set(canonical(xs)) - gallery) for xs in values)}

    fragmented = []
    for key, rows in old_groups.items():
        present = [current_by_id[r["query_id"]] for r in rows if r["query_id"] in current_by_id]
        if not present:
            continue
        refs = {(r["query_image_signature"], ref2(r)) for r in present}
        if len(refs) > 1:
            fragmented.append({"historical_family_id": "oldmf_" + digest(key)[:16],
                               "historical_size": len(rows), "retained_rows": len(present),
                               "current_reference_pairs": sorted([list(x) for x in refs], key=str),
                               "query_ids": [r["query_id"] for r in present]})

    coverage = []
    qids = {r["normalized_query_id"] for r in manifest}
    for p in sorted((repo / "standardized_results").glob("*.json")):
        results = json.loads(p.read_text())
        common = qids & results.keys()
        coverage.append({"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                         "query_count": len(results), "matched": len(common),
                         "missing_query_ids": sorted(qids - results.keys()),
                         "extra_query_ids": sorted(results.keys() - qids),
                         "ranking_length_histogram": summarize_counter(len(results[q].get("retrieved_items", [])) for q in common),
                         "duplicate_ranking_rows": sum(len(results[q].get("retrieved_items", [])) != len(set(results[q].get("retrieved_items", []))) for q in common),
                         "out_of_gallery_ranking_rows": sum(bool(set(results[q].get("retrieved_items", [])) - gallery) for q in common)})

    summary = {"current_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
               "current_parquet_sha256": hashlib.sha256(raw).hexdigest(),
               "historical_commit": OLD_COMMIT, "historical_parquet_sha256": hashlib.sha256(old_raw).hexdigest(),
               "gallery_sha256": hashlib.sha256((repo / "index_signatures.txt").read_bytes()).hexdigest(),
               "current_rows": len(current), "historical_rows": len(old),
               "schema_columns": list(current[0]),
               "gallery_entries": len(gallery_list), "unique_gallery_signatures": len(gallery),
               "single_reference_rows_by_signature": sum(ref2(r) is None for r in current),
               "multi_reference_rows_by_signature": sum(ref2(r) is not None for r in current),
               "single_flag_histogram": dict(Counter(str(r["is_single"]) for r in current)),
               "single_flag_signature_disagreement_rows": sum(bool(r["is_single"]) != (ref2(r) is None) for r in current),
               "current_metadata_families": len(cur_groups),
               "current_family_size_histogram": summarize_counter(map(len, cur_groups.values())),
               "historical_metadata_families_full_release": len(old_groups),
               "historical_family_size_histogram_full_release": summarize_counter(map(len, old_groups.values())),
               "current_unique_first_references": len(reverse),
               "historical_unique_first_references_retained": len(forward),
               "changed_first_reference_rows": sum(r["changed_ref"] for r in comparison),
               "unchanged_instruction_rows": sum(r["instruction_unchanged"] for r in comparison),
               "many_to_one_current_reference_count": sum(len(x) > 1 for x in reverse.values()),
               "one_to_many_historical_reference_count": sum(len(x) > 1 for x in forward.values()),
               "collapsed_signature_rows": sum(r["query_image_signature"] == COLLAPSED_SIGNATURE for r in current),
               "collapsed_signature_distinct_historical_references": len(reverse[COLLAPSED_SIGNATURE]),
               "fragmented_historical_metadata_families": len(fragmented),
               "positive_candidates": candidate_stats("positive_candidates"),
               "negative_candidates": candidate_stats("negative_candidates"),
               "positive_negative_conflict_rows": sum(bool(set(canonical(r["positive_candidates"])) & set(canonical(r["negative_candidates"]))) for r in current),
               "reference_component_count": len(members),
               "largest_reference_component_signature_count": max(map(len, members.values())),
               "strict_eligible_rows": len(eligible),
               "strict_eligible_metadata_families": len({r["intent_id"] for r in eligible}),
               "strict_split": {split: {"rows": sum(r["split"] == split for r in eligible),
                                         "families": len({r["intent_id"] for r in eligible if r["split"] == split}),
                                         "reference_components": len({r["component_id"] for r in eligible if r["split"] == split})}
                                for split in ["development", "heldout"]},
               "screening_waterfall": waterfall,
               "all_exclusion_counts_nonexclusive": dict(Counter(x for reasons in row_reasons.values() for x in reasons)),
               "semantic_validation_status": "not_manually_validated; metadata-screened candidates only"}

    write_json(out / "summary.json", summary)
    write_json(out / "result_coverage.json", coverage)
    write_json(out / "fragmented_families.json", fragmented)
    with (out / "reference_comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison[0])); writer.writeheader(); writer.writerows(comparison)
    write_json(out / "many_to_one_references.json", {k: sorted(v) for k, v in reverse.items() if len(v) > 1})
    print(json.dumps({k: summary[k] for k in ["current_rows", "current_metadata_families", "strict_eligible_rows", "strict_eligible_metadata_families", "strict_split"]}, indent=2), flush=True)

    if args.image_sample:
        # Development only, and force the public issue's collapsed-reference
        # example into this diagnostic sample. This does not adjudicate labels.
        dev_refs = sorted({r["reference_signature"] for r in eligible if r["split"] == "development"})
        sample = random.Random(586).sample(dev_refs, min(args.image_sample, len(dev_refs)))
        signatures = [COLLAPSED_SIGNATURE] + sample
        image_dir = out / "sample_images"; image_dir.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            image_records = list(pool.map(lambda s: fetch_image(s, image_dir), signatures))
        write_json(out / "image_availability_sample.json", image_records)
        print("Image sample decoded", sum(x["decoded"] for x in image_records), "/", len(image_records), flush=True)


if __name__ == "__main__":
    main()
