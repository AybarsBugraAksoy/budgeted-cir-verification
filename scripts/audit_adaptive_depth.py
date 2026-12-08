#!/usr/bin/env python3
"""Independent, model-free audit of the adaptive verification-depth experiment.

Only standard-library modules and NumPy are used. This file deliberately imports
neither the adaptive feature builder nor the router/evaluator implementation.
Historical scores are read only. Reported cross-validation is retrospective
development evidence, not confirmation on an untouched test set.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEPTHS = (20, 30, 40, 50)
POLICIES = tuple(f"original{depth}" for depth in DEPTHS) + (
    "adaptive_depth", "inner_selected_static", "blind_matched_cost", "label_only_oracle")
ALPHAS = (.01, .1, 1., 10.)
PRICES = (0., .005, .01, .02, .04)
FEATURE_NAMES = ("p0_max", "p0_mean", "p0_std", "p0_binary_entropy_mean", "p0_fraction_ge_0_5",
                 "p0_sorted_rank10", "p0_gap_rank10_rank11", "p0_gap_rank1_rank2",
                 "retrieval_gap20_21", "retrieval_gap20_50", "retrieval_gap1_20",
                 "p0_retrieval_rank_correlation")


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def finite(value, name="value"):
    require(not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value), f"{name}: expected finite number")
    return float(value)


def near(actual, expected, name, tolerance=1e-10):
    require(abs(finite(actual, name) - finite(expected, name)) <= tolerance,
            f"{name}: {actual!r} differs from independently computed {expected!r}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def decode(text):
    return json.loads(text, object_pairs_hook=unique_object,
                      parse_constant=lambda value: (_ for _ in ()).throw(AuditError(f"Nonfinite JSON {value}")))


def read_rows(path):
    with Path(path).open() as stream:
        return [decode(line) for line in stream if line.strip()]


def index_rows(rows, field="query_id"):
    result = {}
    for row in rows:
        key = row[field]
        require(isinstance(key, str) and key and key not in result, f"Invalid or duplicate {field}: {key}")
        result[key] = row
    return result


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_raw_cohort(root, cohort):
    """Read historical evidence directly, independently of adaptive prep files."""
    root = Path(root)
    require(cohort in ("development", "retrospective_supplement"), "Unknown cached cohort")
    if cohort == "development":
        metadata_path = root / "results/breadth_development/coverage/top100_manifest.jsonl"
        rankings_path = root / "results/breadth_development/rankings.jsonl"
        scores_path = root / "results/development_full/model_scores.jsonl"
    else:
        metadata_path = root / "results/breadth_fresh/lincir/retrieval_manifest.jsonl"
        rankings_path = root / "results/breadth_fresh/rankings.jsonl"
        scores_path = root / "results/breadth_fresh/model_scores.jsonl"
    metadata, rankings, scores = [index_rows(read_rows(path))
                                 for path in (metadata_path, rankings_path, scores_path)]
    novel_path = root / "results/breadth_development/novel_scores.jsonl"
    novel = index_rows(read_rows(novel_path)) if cohort == "development" else None
    require(set(metadata) == set(rankings) == set(scores), "Historical cached query identities differ")
    require(len(metadata) == (216 if cohort == "development" else 96), "Unexpected historical cohort size")
    result = []
    families = defaultdict(list)
    for qid in sorted(metadata):
        source, rank, original = metadata[qid], rankings[qid], scores[qid]
        ids = source["candidate_ids"][:50]
        values = rank["original_scores"]
        require(len(ids) == len(set(ids)) == len(values) == 50 and ids == rank["candidate_ids"],
                f"Historical candidate identity/order mismatch: {qid}")
        require(original["candidate_ids"] == ids[:len(original["candidate_ids"])],
                f"Historical original-score candidates differ: {qid}")
        require(len(original["candidate_ids"]) == (20 if cohort == "development" else 50),
                f"Historical original-score count differs: {qid}")
        original_values = ([value[0] for value in original["scores"]]
                           if cohort == "development" else original["scores"])
        require(original_values == values[:len(original_values)],
                f"Historical pointwise first-view scores differ: {qid}")
        if novel is not None:
            require(novel[qid]["candidate_ids"] == ids[20:] and novel[qid]["scores"] == values[20:]
                    and novel[qid]["candidate_ranks"] == list(range(21, 51)),
                    f"Historical novel scores do not reproduce: {qid}")
        for key in ("positives", "negatives"):
            require(set(source[key]) == set(original[key]), f"Historical {key} differ: {qid}")
        component = source["component_id"]
        require(component == source["reference_group"] == original["component_id"],
                f"Historical component identity differs: {qid}")
        require(source["intent_id"] == original["intent_id"], f"Historical family identity differs: {qid}")
        row = {"query_id": qid, "component_id": component, "intent_id": source["intent_id"],
               "instruction": source["instruction"], "candidate_ids": ids,
               "original_scores": values, "retrieval_scores": source["retrieval_scores"][:50],
               "positives": source["positives"], "negatives": source["negatives"]}
        require(len(row["retrieval_scores"]) == 50, "Expected 50 inexpensive retrieval scores")
        row["actions"] = {str(depth): rank_and_measure(ids, values, row["positives"], row["negatives"], depth)
                          for depth in DEPTHS}
        row["features"] = feature_values(row["original_scores"][:20], row["retrieval_scores"])
        result.append(row)
        families[component].append(row)
    expected_wordings = 6 if cohort == "development" else 1
    require(len(families) == (36 if cohort == "development" else 96)
            and all(len(rows) == expected_wordings for rows in families.values()),
            "Historical components do not preserve expected wording groups")
    require(all(len({row["intent_id"] for row in rows}) == 1 for rows in families.values()),
            "Historical component has unexpected multiple families")
    sources = [metadata_path, rankings_path, scores_path] + ([novel_path] if novel is not None else [])
    return result, {str(path.relative_to(root)): sha256(path) for path in sources}


def feature_values(first_twenty_scores, retrieval_scores):
    """Exactly twelve pre-expansion features, without labels or later verifier scores."""
    require(len(first_twenty_scores) == 20 and len(retrieval_scores) == 50,
            "Feature extractor permits only 20 verifier scores and 50 retrieval scores")
    p = [finite(value, "early score") for value in first_twenty_scores]
    r = [finite(value, "retrieval score") for value in retrieval_scores]
    require(all(0 <= value <= 1 for value in p), "Invalid first-20 pointwise support")
    ordered_indices = sorted(range(20), key=lambda i: (-p[i], i))
    ordered = [p[index] for index in ordered_indices]
    mean = math.fsum(p) / 20
    std = math.sqrt(math.fsum((value - mean) ** 2 for value in p) / 20)
    clipped = [max(1e-12, min(1 - 1e-12, value)) for value in p]
    entropy = math.fsum(-value * math.log(value) - (1 - value) * math.log(1 - value)
                        for value in clipped) / 20
    score_rank = {index: position + 1 for position, index in enumerate(ordered_indices)}
    numerator = math.fsum((index + 1 - 10.5) * (score_rank[index] - 10.5) for index in range(20))
    denominator = math.fsum((index + 1 - 10.5) ** 2 for index in range(20))
    return [max(p), mean, std, entropy, sum(value >= .5 for value in p) / 20,
            ordered[9], ordered[9] - ordered[10], ordered[0] - ordered[1],
            r[19] - r[20], r[19] - r[49], r[0] - r[19], numerator / denominator]


def component_folds(components, count, salt):
    components = list(components)
    require(len(components) == len(set(components)) and len(components) >= count >= 2,
            "Invalid component fold assignment")
    ordered = sorted(components, key=lambda component:
                     (hashlib.sha256(f"{salt}:{component}".encode()).hexdigest(), component))
    return {component: position % count for position, component in enumerate(ordered)}


def rank_and_measure(ids, scores, positives, negatives, depth):
    require(depth in DEPTHS, "Undeclared verification depth")
    require(len(ids) == len(scores) == 50 and len(set(ids)) == 50,
            "Require exactly 50 distinct cached candidates and scores")
    values = [finite(value, "pointwise score") for value in scores]
    require(all(0 <= value <= 1 for value in values), "Invalid pointwise probability")
    positive, negative = set(positives), set(negatives)
    require(positive and not positive.intersection(negative), "Missing or overlapping known labels")
    ranking = [ids[i] for i in sorted(range(depth), key=lambda i: (-values[i], i))]
    hit = 0
    precisions = []
    for position, candidate in enumerate(ranking[:10], 1):
        if candidate in positive:
            hit += 1
            precisions.append(hit / position)
    return {"ranking": ranking,
            "ap10": math.fsum(precisions) / min(10, len(positive)),
            "explicit_negative_rate10": sum(candidate in negative for candidate in ranking[:10]) / 10,
            "unjudged_rate10": sum(candidate not in positive and candidate not in negative
                                    for candidate in ranking[:10]) / 10}


def linear_quantile(values, probability):
    require(values and 0 <= probability <= 1, "Invalid quantile request")
    values = sorted(finite(value) for value in values)
    position = (len(values) - 1) * probability
    lower = int(math.floor(position))
    fraction = position - lower
    return values[lower] if lower == len(values) - 1 else values[lower] * (1 - fraction) + values[lower + 1] * fraction


def fit_ridge(features, targets, alpha):
    """Independent centered ridge solve; the intercept is never penalized."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    require(x.ndim == 2 and y.ndim == 2 and len(x) == len(y) > 0,
            "Invalid ridge training shapes")
    require(np.isfinite(x).all() and np.isfinite(y).all() and alpha > 0,
            "Nonfinite ridge training data or nonpositive penalty")
    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0, ddof=0)
    scale = np.where(scale < 1e-12, 1., scale)
    z = (x - mean) / scale
    intercept = np.mean(y, axis=0)
    coefficient = np.linalg.solve(z.T @ z + len(x) * alpha * np.eye(x.shape[1]), z.T @ (y - intercept))
    return {"mean": mean, "scale": scale, "intercept": intercept, "coefficient": coefficient}


def predict_ridge(model, features):
    x = np.asarray(features, dtype=np.float64)
    return ((x - model["mean"]) / model["scale"]) @ model["coefficient"] + model["intercept"]


def targets(rows):
    return [[row["actions"][str(depth)]["ap10"] - row["actions"]["20"]["ap10"]
             for depth in DEPTHS[1:]] for row in rows]


def fitted_on(rows, alpha):
    return fit_ridge([row["features"] for row in rows], targets(rows), alpha)


def delta_predictions(model, rows):
    expanded = predict_ridge(model, [row["features"] for row in rows])
    return {row["query_id"]: [0., *values.tolist()] for row, values in zip(rows, expanded)}


def choose_depth(predicted_deltas, price):
    require(len(predicted_deltas) == 4 and predicted_deltas[0] == 0.,
            "Router requires four AP deltas with exact zero for depth 20")
    utilities = [finite(delta) - price * (depth - 20) / 30 for depth, delta in zip(DEPTHS, predicted_deltas)]
    maximum = max(utilities)
    return next(depth for depth, value in zip(DEPTHS, utilities) if maximum - value <= 1e-12), utilities


def component_records(rows, chosen):
    grouped = defaultdict(list)
    for row in rows:
        depth = chosen[row["query_id"]]
        require(depth in DEPTHS, "Policy chose an undeclared depth")
        grouped[row["component_id"]].append((row["actions"][str(depth)], depth))
    records = []
    for component, local in sorted(grouped.items()):
        records.append({"component_id": component,
                        "mean_ap10": math.fsum(value["ap10"] for value, _ in local) / len(local),
                        "worst_wording_ap10": min(value["ap10"] for value, _ in local),
                        "explicit_negative_rate10": math.fsum(value["explicit_negative_rate10"] for value, _ in local) / len(local),
                        "unjudged_rate10": math.fsum(value["unjudged_rate10"] for value, _ in local) / len(local),
                        "mean_depth": math.fsum(depth for _, depth in local) / len(local)})
    return records


def summarize_components(records):
    require(records, "Cannot summarize an empty component set")
    return {field: math.fsum(record[field] for record in records) / len(records)
            for field in ("mean_ap10", "worst_wording_ap10", "explicit_negative_rate10",
                          "unjudged_rate10", "mean_depth")}


def summary_for(rows, chosen):
    return summarize_components(component_records(rows, chosen))


def feasible(summary, original50):
    return (summary["mean_ap10"] + 1e-12 >= original50["mean_ap10"] - .01
            and summary["worst_wording_ap10"] + 1e-12 >= original50["worst_wording_ap10"] - .01
            and summary["explicit_negative_rate10"] <= original50["explicit_negative_rate10"] + .005 + 1e-12)


def independent_inner_selection(rows, folds):
    """Fit every scaler/model inside the declared grouped inner training fold."""
    require(set(folds) == {row["component_id"] for row in rows}, "Inner fold components differ")
    reference = summary_for(rows, {row["query_id"]: 50 for row in rows})
    search = []
    by_alpha = {}
    for alpha in ALPHAS:
        predictions = {}
        for fold in sorted(set(folds.values())):
            train = [row for row in rows if folds[row["component_id"]] != fold]
            validation = [row for row in rows if folds[row["component_id"]] == fold]
            require(train and validation and not ({row["component_id"] for row in train}
                                                  & {row["component_id"] for row in validation}),
                    "Inner training and validation components overlap")
            predictions.update(delta_predictions(fitted_on(train, alpha), validation))
        by_alpha[alpha] = predictions
        for price in PRICES:
            choices = {qid: choose_depth(values, price)[0] for qid, values in predictions.items()}
            summary = summary_for(rows, choices)
            search.append({"alpha": alpha, "price": price, "summary": summary,
                           "feasible": feasible(summary, reference)})
    eligible = [record for record in search if record["feasible"]]
    selected = min(eligible, key=lambda record: (record["summary"]["mean_depth"],
                                                -record["summary"]["mean_ap10"],
                                                record["summary"]["explicit_negative_rate10"],
                                                -record["alpha"], record["price"])) if eligible else None
    static = next(depth for depth in DEPTHS
                  if feasible(summary_for(rows, {row["query_id"]: depth for row in rows}), reference))
    return {"reference50": reference, "router_search": search,
            "selected_router": selected, "selected_static_depth": static,
            "inner_predictions_by_alpha": by_alpha,
            "static_search": [{"depth": depth, **summary_for(rows, {row["query_id"]: depth for row in rows})}
                              for depth in DEPTHS]}


def independent_nested_predictions(rows):
    outer = component_folds(sorted({row["component_id"] for row in rows}), 6, "adaptive-depth-outer-v1")
    predictions, selections = [], []
    for fold in range(6):
        train = [row for row in rows if outer[row["component_id"]] != fold]
        test = [row for row in rows if outer[row["component_id"]] == fold]
        inner = component_folds(sorted({row["component_id"] for row in train}), 5,
                                f"adaptive-depth-inner-v1:{fold}")
        selection = independent_inner_selection(train, inner)
        selected = selection["selected_router"]
        predicted = delta_predictions(fitted_on(train, selected["alpha"]), test) if selected else None
        for row in test:
            qid = row["query_id"]
            depth, utility = choose_depth(predicted[qid], selected["price"]) if selected else (50, None)
            predictions.append({"query_id": qid, "component_id": row["component_id"], "outer_fold": fold,
                                "selected_mode": "ridge" if selected else "fallback50",
                                "selected_alpha": selected["alpha"] if selected else None,
                                "selected_price": selected["price"] if selected else None,
                                "chosen_depth": depth,
                                "predicted_ap_deltas": dict(zip(map(str, DEPTHS), predicted[qid])) if selected else None,
                                "predicted_utilities": dict(zip(map(str, DEPTHS), utility)) if selected else None,
                                "inner_selected_static_depth": selection["selected_static_depth"]})
        selection["inner_folds"] = inner
        selection["outer_fold"] = fold
        selections.append(selection)
    return sorted(predictions, key=lambda row: row["query_id"]), selections, outer


def blind_matched_component_records(rows, choices, outer):
    """Exactly average each fold's six observed action vectors over recipients.

    Component minima are computed within each six-wording assignment before
    averaging, rather than minimizing already averaged wording AP values.
    """
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["component_id"]].append(row)
    for local in grouped.values():
        local.sort(key=lambda row: row["query_id"])
    records = []
    for component, recipient in sorted(grouped.items()):
        donors = sorted(key for key in grouped if outer[key] == outer[component])
        assigned = []
        for donor in donors:
            vector = [choices[row["query_id"]] for row in grouped[donor]]
            require(len(vector) == len(recipient) == 6, "Blind matching requires complete six-wording components")
            assignment = {row["query_id"]: depth for row, depth in zip(recipient, vector)}
            assigned.append(component_records(recipient, assignment)[0])
        summary = summarize_components(assigned)
        records.append({"component_id": component, **summary})
    near(sum(record["mean_depth"] for record in records),
         sum(record["mean_depth"] for record in component_records(rows, choices)),
         "Blind matching must preserve expected total verification depth")
    return records


def independent_bootstrap(records_by_policy, seed=58620261123, replicates=10000):
    units = sorted(record["component_id"] for record in records_by_policy["adaptive_depth"])
    require(len(units) == len(set(units)) and units, "Invalid bootstrap component identity set")
    indexed = {policy: {record["component_id"]: record for record in records}
               for policy, records in records_by_policy.items()}
    require(all(set(records) == set(units) for records in indexed.values()),
            "Policies have different bootstrap components")
    fields = ("mean_ap10", "worst_wording_ap10", "explicit_negative_rate10", "unjudged_rate10", "mean_depth")
    generator = random.Random(seed)
    draws = [[generator.randrange(len(units)) for _ in units] for _ in range(replicates)]
    contrasts = {}
    for policy, other in indexed.items():
        if policy == "adaptive_depth":
            continue
        contrasts[f"adaptive_depth_minus_{policy}"] = {}
        for field in fields:
            difference = np.array([indexed["adaptive_depth"][unit][field] - other[unit][field] for unit in units])
            samples = np.mean(difference[np.asarray(draws)], axis=1).tolist()
            contrasts[f"adaptive_depth_minus_{policy}"][field] = {
                "estimate": math.fsum(difference.tolist()) / len(units),
                "ci95": [linear_quantile(samples, .025), linear_quantile(samples, .975)]}
    return contrasts, hashlib.sha256(json.dumps(draws, separators=(",", ":")).encode()).hexdigest()


def independent_gate(summaries, contrasts, depths):
    adaptive, original = summaries["adaptive_depth"], summaries["original50"]
    return {
        "mean_depth_at_most40": adaptive["mean_depth"] <= 40. + 1e-12,
        "mean_ap_delta50_ci_lower_above_minus_one_pp":
            contrasts["adaptive_depth_minus_original50"]["mean_ap10"]["ci95"][0] > -.01 + 1e-12,
        "worst_wording_ap_at_least50_minus_one_pp":
            adaptive["worst_wording_ap10"] + 1e-12 >= original["worst_wording_ap10"] - .01,
        "negative_rate_at_most50_plus_half_pp":
            adaptive["explicit_negative_rate10"] <= original["explicit_negative_rate10"] + .005 + 1e-12,
        "at_least_two_distinct_chosen_depths": len(set(depths)) >= 2,
        "ap_delta_blind_control_ci_lower_positive":
            contrasts["adaptive_depth_minus_blind_matched_cost"]["mean_ap10"]["ci95"][0] > 1e-12,
    }


def serialized_model(model, alpha):
    return {"feature_names": list(FEATURE_NAMES), "alpha": alpha,
            "center": model["mean"].tolist(), "scale": model["scale"].tolist(),
            "intercept": model["intercept"].tolist(), "coefficients": model["coefficient"].tolist(),
            "targets": [f"ap{depth}_minus_ap20" for depth in DEPTHS[1:]],
            "objective": "mean squared error plus alpha times coefficient squared norm; unpenalized intercept"}


def serialized_selection(selection):
    selected = selection["selected_router"]
    choice = {"mode": "ridge" if selected else "fallback50", "alpha": selected["alpha"] if selected else None,
              "price": selected["price"] if selected else None}
    search = []
    for item in selection["router_search"]:
        predictions = selection["inner_predictions_by_alpha"][item["alpha"]]
        counts = Counter(choose_depth(values, item["price"])[0] for values in predictions.values())
        search.append({"alpha": item["alpha"], "price": item["price"], **item["summary"],
                       "feasible": item["feasible"], "depth_counts": {str(depth): count for depth, count in sorted(counts.items())}})
    folds = selection["inner_folds"]
    result = {"inner_folds": [{"inner_fold": fold, "test_components": sorted(component for component, index in folds.items() if index == fold)}
                              for fold in sorted(set(folds.values()))],
              "reference50": selection["reference50"], "router_search": search, "selected_router": choice,
              "static_search": selection["static_search"], "selected_static_depth": selection["selected_static_depth"]}
    if "outer_fold" in selection:
        result = {"outer_fold": selection["outer_fold"], **result}
    return result


def policy_results(rows, predictions, outer):
    lookup = index_rows(predictions)
    choices = {f"original{depth}": {row["query_id"]: depth for row in rows} for depth in DEPTHS}
    choices["adaptive_depth"] = {qid: row["chosen_depth"] for qid, row in lookup.items()}
    choices["inner_selected_static"] = {qid: row["inner_selected_static_depth"] for qid, row in lookup.items()}
    choices["label_only_oracle"] = {row["query_id"]: min(DEPTHS, key=lambda depth: (-row["actions"][str(depth)]["ap10"], depth)) for row in rows}
    components = {policy: component_records(rows, selected) for policy, selected in choices.items()}
    components["blind_matched_cost"] = blind_matched_component_records(rows, choices["adaptive_depth"], outer)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["component_id"]].append(row)
    for local in grouped.values():
        local.sort(key=lambda row: row["query_id"])
    query_records = []
    for policy in POLICIES:
        for component, local in sorted(grouped.items()):
            vectors = [[choices["adaptive_depth"][row["query_id"]] for row in grouped[donor]]
                       for donor in sorted(grouped) if outer[donor] == outer[component]] if policy == "blind_matched_cost" else None
            for position, row in enumerate(local):
                if vectors is None:
                    depth = choices[policy][row["query_id"]]
                    metrics = {name: row["actions"][str(depth)][name]
                               for name in ("ap10", "explicit_negative_rate10", "unjudged_rate10")}
                else:
                    depth = math.fsum(vector[position] for vector in vectors) / len(vectors)
                    metrics = {name: math.fsum(row["actions"][str(vector[position])][name] for vector in vectors) / len(vectors)
                               for name in ("ap10", "explicit_negative_rate10", "unjudged_rate10")}
                query_records.append({"query_id": row["query_id"], "component_id": component,
                                      "intent_id": row["intent_id"], "reference_group": component,
                                      "outer_fold": outer[component], "policy": policy,
                                      "logical_checks": depth, **metrics})
    summaries = {}
    for policy in POLICIES:
        depths = [row["logical_checks"] for row in query_records if row["policy"] == policy]
        if policy == "blind_matched_cost":
            depths = list(choices["adaptive_depth"].values())
        counts = Counter(depths)
        summaries[policy] = {**summarize_components(components[policy]), "p90_depth": linear_quantile(depths, .9),
                             "total_logical_checks": math.fsum(depths),
                             "mean_image_presentations_proxy": 2 * math.fsum(depths) / len(depths),
                             "depth_counts": {str(depth): count for depth, count in sorted(counts.items())},
                             "distinct_chosen_depths": len(counts),
                             "logical_check_reduction_vs50": 1 - math.fsum(depths) / len(depths) / 50}
    return choices, components, query_records, summaries


def compare_tree(actual, expected, name="report", tolerance=1e-9):
    """Compare independently reconstructed JSON, rejecting omissions and extras."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), f"{name}: field set differs")
        for key in expected:
            compare_tree(actual[key], expected[key], f"{name}.{key}", tolerance)
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, (list, tuple)) and len(actual) == len(expected), f"{name}: length differs")
        for index, (a, e) in enumerate(zip(actual, expected)):
            compare_tree(a, e, f"{name}[{index}]", tolerance)
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        require(actual == expected, f"{name}: value differs")
    elif isinstance(expected, (int, float)):
        near(actual, expected, name, tolerance)
    else:
        raise AuditError(f"Unsupported expected value at {name}")


def verify_prepared(path, raw):
    prepared = index_rows(read_rows(path))
    require(set(prepared) == {row["query_id"] for row in raw}, "Prepared query identities differ from raw caches")
    for row in raw:
        actual = prepared[row["query_id"]]
        for field in ("query_id", "component_id", "intent_id", "instruction", "candidate_ids", "original_scores", "retrieval_scores"):
            compare_tree(actual[field], row[field], f"prepared[{row['query_id']}].{field}")
        for field in ("positives", "negatives"):
            require(set(actual[field]) == set(row[field]), f"Prepared {field} differ from raw caches")
        require(actual["feature_names"] == list(FEATURE_NAMES), "Prepared feature order differs")
        compare_tree(actual["feature_values"], row["features"], f"features[{row['query_id']}]")
        compare_tree(actual["features"], dict(zip(FEATURE_NAMES, row["features"])), f"feature mapping[{row['query_id']}]")
        for depth in DEPTHS:
            compare_tree(actual["actions"][str(depth)], {**row["actions"][str(depth)], "logical_checks": depth},
                         f"prepared action[{row['query_id']}][{depth}]")
    return prepared


def verify_protocol(root, path):
    protocol = decode(path.read_text())
    sidecar = path.with_suffix(".sha256")
    require(sidecar.exists() and sidecar.read_text().split()[0] == sha256(path), "Protocol digest sidecar differs")
    require(protocol["all_development_labels_and_pointwise_scores_previously_observed"] is True
            and protocol["supplement_previously_observed_and_excluded_from_selection"] is True
            and protocol["untouched_confirmation"] is False, "Protocol must disclose retrospective cohort status")
    sources = protocol["source_artifacts"]
    require(sources and len({item["path"] for item in sources}) == len(sources), "Duplicate or missing source bindings")
    bound = set()
    for item in sources:
        target = Path(item["path"])
        target = target if target.is_absolute() else root / target
        require(target.exists() and sha256(target) == item["sha256"], f"Frozen source differs: {target}")
        bound.add(str(target.resolve()))
    required = ["scripts/audit_adaptive_depth.py", "scripts/evaluate_adaptive_depth.py", "src/adaptive_depth_router.py",
                "src/adaptive_depth_features.py", "src/adaptive_depth_pipeline.py", "results/adaptive_depth/analysis_plan.json",
                "results/adaptive_depth/development_inputs.jsonl", "results/adaptive_depth/retrospective_supplement_inputs.jsonl"]
    require(all(str((root / name).resolve()) in bound for name in required), "Protocol omitted a required new source")
    return protocol, bound


def independent_gain_diagnostics(rows, predictions, folds):
    lookup = index_rows(rows)
    available = [row for row in predictions if row["predicted_ap_deltas"] is not None]
    output = {}
    for position, depth in enumerate(DEPTHS[1:]):
        fitted_errors, zero_errors, mean_errors = [], [], []
        for prediction in available:
            row = lookup[prediction["query_id"]]
            delta = row["actions"][str(depth)]["ap10"] - row["actions"]["20"]["ap10"]
            fitted_errors.append((prediction["predicted_ap_deltas"][str(depth)] - delta) ** 2)
            zero_errors.append(delta ** 2)
            mean_errors.append((folds[prediction["outer_fold"]]["training_mean_target_deltas"][position] - delta) ** 2)
        mean_error = math.fsum(mean_errors) / len(mean_errors) if mean_errors else None
        mse = math.fsum(fitted_errors) / len(fitted_errors) if fitted_errors else None
        output[str(depth)] = {"oof_mse": mse,
                              "zero_gain_baseline_mse": math.fsum(zero_errors) / len(zero_errors) if zero_errors else None,
                              "outer_training_mean_gain_baseline_mse": mean_error,
                              "relative_to_outer_training_mean_r2": None if not mean_error else 1 - mse / mean_error}
    return {"predicted_query_count": len(available), "fallback50_query_count_excluded": len(predictions) - len(available), "actions": output}


def audit_experiment(root, directory, protocol_path):
    protocol, bound = verify_protocol(root, protocol_path)
    development, dev_sources = load_raw_cohort(root, "development")
    supplement, supplement_sources = load_raw_cohort(root, "retrospective_supplement")
    sources = {**dev_sources, **supplement_sources}
    require(all(str((root / name).resolve()) in bound for name in sources), "Protocol omitted a historical raw cache")
    require(not {row["component_id"] for row in development}.intersection(row["component_id"] for row in supplement),
            "Supplement and DEV share reference components")
    verify_prepared(directory / "development_inputs.jsonl", development)
    verify_prepared(directory / "retrospective_supplement_inputs.jsonl", supplement)
    static = decode((directory / "static_controls.json").read_text())
    for cohort, raw in (("development", development), ("retrospective_supplement", supplement)):
        require(static[cohort]["query_count"] == len(raw)
                and static[cohort]["component_count"] == len({row["component_id"] for row in raw}),
                "Static-control cohort counts differ")
        for depth in DEPTHS:
            summary = summary_for(raw, {row["query_id"]: depth for row in raw})
            del summary["mean_depth"]
            if cohort == "retrospective_supplement":
                summary["worst_wording_ap10"] = None
            summary.update(logical_checks_per_query=depth, logical_checks_total=depth * len(raw))
            compare_tree(static[cohort]["actions"][str(depth)], summary, f"static controls[{cohort}][{depth}]")
    analysis_path = directory / "analysis.json"
    analysis = decode(analysis_path.read_text())
    require(analysis["protocol_sha256"] == sha256(protocol_path), "Analysis uses a different protocol")
    require(analysis["feature_names"] == list(FEATURE_NAMES) and analysis["actions"] == list(DEPTHS), "Analysis feature/action contract differs")
    for path, digest in analysis["source_inputs"].items():
        require(sha256(Path(path)) == digest, f"Analysis input digest differs: {path}")
    predictions, selections, outer = independent_nested_predictions(development)
    compare_tree(read_rows(directory / "nested_cv_predictions.jsonl"), predictions, "nested_cv_predictions")
    expected_selections = [serialized_selection(selection) for selection in selections]
    compare_tree(decode((directory / "inner_selection.json").read_text()), expected_selections, "inner_selection")
    folds = []
    for fold, selection in enumerate(selections):
        train = [row for row in development if outer[row["component_id"]] != fold]
        selected = selection["selected_router"]
        folds.append({"outer_fold": fold,
                      "test_components": sorted(component for component, index in outer.items() if index == fold),
                      "train_components": sorted({row["component_id"] for row in train}),
                      "training_mean_target_deltas": np.mean(np.asarray(targets(train)), axis=0).tolist(),
                      "fitted_model": serialized_model(fitted_on(train, selected["alpha"]), selected["alpha"]) if selected else None})
    compare_tree(decode((directory / "outer_folds.json").read_text()), folds, "outer_folds")
    choices, components, query_records, summaries = policy_results(development, predictions, outer)
    actual_components = sorted(read_rows(directory / "component_metrics.jsonl"), key=lambda row: (row["policy"], row["component_id"]))
    expected_components = sorted([{**row, "policy": policy} for policy in POLICIES for row in components[policy]],
                                 key=lambda row: (row["policy"], row["component_id"]))
    compare_tree(actual_components, expected_components, "component_metrics")
    with (directory / "per_query_policy_metrics.csv").open() as stream:
        actual_queries = list(csv.DictReader(stream))
    require(len(actual_queries) == len(query_records), "Per-query policy row count differs")
    for actual, expected in zip(actual_queries, query_records):
        for field, value in expected.items():
            if isinstance(value, (int, float)):
                near(float(actual[field]), value, f"per_query[{field}]")
            else:
                require(actual[field] == value, f"Per-query policy identity differs: {field}")
    compare_tree(analysis["development"]["summaries"], summaries, "development summaries")
    contrasts, draw_hash = independent_bootstrap(components)
    compare_tree(analysis["development"]["contrasts"], contrasts, "paired bootstrap contrasts")
    bootstrap = analysis["development"]["bootstrap"]
    require(bootstrap["replicates"] == 10000 and bootstrap["seed"] == 58620261123
            and bootstrap["sorted_component_ids"] == sorted(outer)
            and bootstrap["draw_indices_sha256"] == draw_hash, "Bootstrap sampling contract differs")
    conditions = independent_gate(summaries, contrasts, choices["adaptive_depth"].values())
    decision = analysis["development"]["feasibility"]
    compare_tree(decision["conditions"], conditions, "feasibility conditions")
    require(decision["all_passed"] is all(conditions.values()), "Conjunctive feasibility decision differs")
    diagnostics = independent_gain_diagnostics(development, predictions, folds)
    actual_diagnostics = analysis["development"]["gain_prediction_diagnostics"]
    compare_tree({key: actual_diagnostics[key] for key in diagnostics}, diagnostics, "gain diagnostics")
    final_folds = component_folds(sorted(outer), 6, "adaptive-depth-final-v1")
    final_selection = independent_inner_selection(development, final_folds)
    final_selection["inner_folds"] = final_folds
    actual_final = decode((directory / "final_model.json").read_text())
    compare_tree(actual_final["selection"], serialized_selection(final_selection), "final grouped selection")
    selected = final_selection["selected_router"]
    final_model = fitted_on(development, selected["alpha"]) if selected else None
    compare_tree(actual_final["model"], serialized_model(final_model, selected["alpha"]) if selected else None, "final ridge model")
    require(actual_final["train_components"] == sorted(outer), "Final training components differ")
    final_predictions = delta_predictions(final_model, supplement) if final_model else None
    supplementary = []
    supplement_choices = {f"original{depth}": {row["query_id"]: depth for row in supplement} for depth in DEPTHS}
    supplement_choices["adaptive_depth"] = {}
    supplement_choices["inner_selected_static"] = {row["query_id"]: final_selection["selected_static_depth"] for row in supplement}
    supplement_choices["label_only_oracle"] = {row["query_id"]: min(DEPTHS, key=lambda depth: (-row["actions"][str(depth)]["ap10"], depth)) for row in supplement}
    for row in supplement:
        qid = row["query_id"]
        depth = choose_depth(final_predictions[qid], selected["price"])[0] if selected else 50
        supplement_choices["adaptive_depth"][qid] = depth
        supplementary.append({"query_id": qid, "component_id": row["component_id"], "chosen_depth": depth,
                              "selected_mode": "ridge" if selected else "fallback50",
                              "selected_alpha": selected["alpha"] if selected else None,
                              "selected_price": selected["price"] if selected else None,
                              "predicted_ap_deltas": dict(zip(map(str, DEPTHS), final_predictions[qid])) if selected else None})
    compare_tree(read_rows(directory / "retrospective_predictions.jsonl"), supplementary, "retrospective predictions")
    supplemental_summaries = {}
    for policy, chosen in supplement_choices.items():
        summary = summary_for(supplement, chosen)
        del summary["worst_wording_ap10"]
        depths = list(chosen.values())
        summary.update(p90_depth=linear_quantile(depths, .9), depth_counts={str(depth): count for depth, count in sorted(Counter(depths).items())})
        supplemental_summaries[policy] = summary
    compare_tree(analysis["retrospective_supplement"]["summaries"], supplemental_summaries, "retrospective summaries")
    require(analysis["retrospective_supplement"]["query_count"] == 96
            and analysis["retrospective_supplement"]["component_count"] == 96, "Supplement cohort count differs")
    cost = analysis["cost_scope"]
    require(cost["cached_replay"] is True and cost["new_model_judgments"] == 0
            and cost["actual_new_runtime_savings_measured"] is False and cost["actual_tokens_avoided_measured"] is False,
            "Cached judgment counts must not become measured runtime or token savings")
    return {"status": "PASS", "protocol_sha256": sha256(protocol_path), "analysis_sha256": sha256(analysis_path),
            "all_new_sources_and_raw_caches_verified": True,
            "nested_selections_models_predictions_reconstructed": True,
            "rankings_metrics_blind_bootstrap_gate_verified": True,
            "previously_observed_cohort_status_verified": True,
            "independent_implementation": "standard library and NumPy; imports no primary feature, router, pipeline or evaluator modules",
            "development_queries": len(development), "development_components": len(outer),
            "retrospective_supplement_queries": len(supplement), "source_artifact_count": len(protocol["source_artifacts"]),
            "raw_source_sha256": sources, "bootstrap_draw_indices_sha256": draw_hash,
            "feasibility_passed": all(conditions.values()),
            "scope": "Retrospective development reconstruction; neither untouched confirmation nor measured neural runtime savings."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/adaptive_depth")
    parser.add_argument("--protocol", type=Path, default=ROOT / "results/adaptive_depth/protocol.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/adaptive_depth/independent_audit.json")
    args = parser.parse_args(argv)
    try:
        result = audit_experiment(args.root, args.directory, args.protocol)
    except (AuditError, KeyError, OSError, TypeError, ValueError) as error:
        result = {"status": "FAIL", "error": str(error),
                  "all_new_sources_and_raw_caches_verified": False,
                  "nested_selections_models_predictions_reconstructed": False,
                  "rankings_metrics_blind_bootstrap_gate_verified": False}
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(result, indent=2))
        raise SystemExit(1)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "output": str(args.output), "feasibility_passed": result["feasibility_passed"]}, indent=2))


if __name__ == "__main__":
    main()
