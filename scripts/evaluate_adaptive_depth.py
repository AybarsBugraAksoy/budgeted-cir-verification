#!/usr/bin/env python3
"""Frozen, retrospective development feasibility test for adaptive depth.

All 216 queries and their public outcomes predate this study.  Grouped nested
cross-validation avoids fitting on a test component, but cannot make this an
untouched confirmation study.  Bootstrap intervals condition on fitted OOF
predictions; they do not repeat model selection or remove training dependence.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from adaptive_depth_router import ACTIONS, NUMERIC_TOLERANCE, choose_actions, component_folds, fit_ridge

FEATURE_NAMES = (
    "p0_max", "p0_mean", "p0_std", "p0_binary_entropy_mean", "p0_fraction_ge_0_5",
    "p0_sorted_rank10", "p0_gap_rank10_rank11", "p0_gap_rank1_rank2",
    "retrieval_gap20_21", "retrieval_gap20_50", "retrieval_gap1_20", "p0_retrieval_rank_correlation",
)
ALPHAS = (.01, .1, 1., 10.)
PRICES = (0., .005, .01, .02, .04)
POLICIES = tuple(f"original{k}" for k in ACTIONS) + (
    "adaptive_depth", "inner_selected_static", "blind_matched_cost", "label_only_oracle",
)
METRICS = ("mean_ap10", "worst_wording_ap10", "explicit_negative_rate10", "unjudged_rate10", "mean_depth")
BOOTSTRAP_SEED = 58620261123
BOOTSTRAP_REPLICATES = 10_000


def mean(values):
    return math.fsum(values) / len(values)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_rows(path, data):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in data))


def validate_protocol(protocol_path):
    digest_path = Path(protocol_path).with_suffix(".sha256")
    if not digest_path.is_file() or digest_path.read_text().split()[0] != sha(protocol_path):
        raise ValueError("Frozen protocol digest sidecar is missing or changed")
    protocol = json.loads(Path(protocol_path).read_text())
    sources = protocol.get("source_artifacts")
    if not isinstance(sources, list) or not sources:
        raise ValueError("Frozen protocol must bind all source artifacts")
    bound = {}
    for source in sources:
        path = Path(source["path"])
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file() or sha(path) != source["sha256"]:
            raise ValueError(f"Frozen source changed or missing: {path}")
        bound[str(path.resolve())] = source["sha256"]
    required = [ROOT / "src/adaptive_depth_router.py", Path(__file__).resolve(), ROOT / "results/adaptive_depth/analysis_plan.json"]
    if any(str(path.resolve()) not in bound for path in required):
        raise ValueError("Protocol must bind router, evaluator and analysis plan")
    plan = ROOT / "results/adaptive_depth/analysis_plan.json"
    if protocol.get("analysis_plan_sha256", sha(plan)) != sha(plan):
        raise ValueError("Analysis plan hash differs from frozen protocol")
    specification = json.loads(plan.read_text())
    if (specification["actions"] != list(ACTIONS) or specification["feature_names"] != list(FEATURE_NAMES)
            or specification["ridge_alphas"] != list(ALPHAS) or specification["cost_prices"] != list(PRICES)
            or specification["bootstrap"]["seed"] != BOOTSTRAP_SEED
            or specification["bootstrap"]["replicates"] != BOOTSTRAP_REPLICATES):
        raise ValueError("Frozen plan differs from evaluator constants")
    return protocol


def validate_data(rows, expected_queries=None, expected_components=None, complete_wordings=True):
    if not rows or len({r["query_id"] for r in rows}) != len(rows):
        raise ValueError("Queries must be nonempty and unique")
    if expected_queries is not None and len(rows) != expected_queries:
        raise ValueError("Unexpected query count")
    groups = defaultdict(list)
    for row in rows:
        groups[row["component_id"]].append(row)
        if tuple(row["feature_names"]) != FEATURE_NAMES or len(row["feature_values"]) != len(FEATURE_NAMES):
            raise ValueError("Frozen feature names or dimension changed")
        if any(not math.isfinite(v) for v in row["feature_values"]):
            raise ValueError("Nonfinite feature value")
        if row["feature_values"] != [row["features"][name] for name in FEATURE_NAMES]:
            raise ValueError("Feature representations differ")
        if set(row["actions"]) != set(map(str, ACTIONS)):
            raise ValueError("Frozen action set changed")
        for depth in ACTIONS:
            action = row["actions"][str(depth)]
            if len(action["ranking"]) != depth or len(set(action["ranking"])) != depth:
                raise ValueError("Static ranking must include every selected candidate exactly once")
            for metric in ("ap10", "explicit_negative_rate10", "unjudged_rate10"):
                if not math.isfinite(action[metric]) or not 0 <= action[metric] <= 1:
                    raise ValueError("Invalid public-label metric")
    if expected_components is not None and len(groups) != expected_components:
        raise ValueError("Unexpected component count")
    if complete_wordings:
        if any(len(g) != 6 for g in groups.values()):
            raise ValueError("All six wordings must remain in each DEV component")
        for field in ("intent_id", "reference_group"):
            if len({r[field] for r in rows}) != len(groups) or any(len({r[field] for r in g}) != 1 for g in groups.values()):
                raise ValueError("DEV families, reference groups and components must be one-to-one")
    return sorted(groups)


def feature_matrix(rows):
    """The only row fields made available to a fitted model at inference."""
    return np.asarray([r["feature_values"] for r in rows], dtype=float)


def target_matrix(rows):
    return np.asarray([[r["actions"][str(k)]["ap10"] - r["actions"]["20"]["ap10"] for k in ACTIONS[1:]] for r in rows])


def metrics_for_depths(rows, depths):
    if len(rows) != len(depths):
        raise ValueError("Every query needs one chosen depth")
    grouped = defaultdict(list)
    for row, depth in zip(rows, depths):
        if depth not in ACTIONS:
            raise ValueError("Chosen depth is outside the frozen action set")
        grouped[row["component_id"]].append((row["actions"][str(depth)], depth))
    components = []
    for component, values in sorted(grouped.items()):
        components.append({
            "component_id": component,
            "mean_ap10": mean([a["ap10"] for a, _ in values]),
            "worst_wording_ap10": min(a["ap10"] for a, _ in values),
            "explicit_negative_rate10": mean([a["explicit_negative_rate10"] for a, _ in values]),
            "unjudged_rate10": mean([a["unjudged_rate10"] for a, _ in values]),
            "mean_depth": mean([k for _, k in values]),
        })
    return {metric: mean([c[metric] for c in components]) for metric in METRICS}


def satisfies_constraints(summary, reference):
    tol = NUMERIC_TOLERANCE
    return (summary["mean_ap10"] + tol >= reference["mean_ap10"] - .01
            and summary["worst_wording_ap10"] + tol >= reference["worst_wording_ap10"] - .01
            and summary["explicit_negative_rate10"] <= reference["explicit_negative_rate10"] + .005 + tol)


def select_settings(rows, n_folds, salt, alphas=ALPHAS, prices=PRICES):
    """Select on grouped OOF training-component predictions only."""
    folds = component_folds([r["component_id"] for r in rows], n_folds, salt)
    reference = metrics_for_depths(rows, [50] * len(rows))
    search = []
    for alpha in alphas:
        predictions = np.empty((len(rows), len(ACTIONS)), dtype=float)
        seen = np.zeros(len(rows), dtype=int)
        for test_components in folds:
            test_set = set(test_components)
            train = [r for r in rows if r["component_id"] not in test_set]
            test_indexes = [i for i, r in enumerate(rows) if r["component_id"] in test_set]
            test = [rows[i] for i in test_indexes]
            model = fit_ridge(feature_matrix(train), target_matrix(train), FEATURE_NAMES, alpha)
            predictions[test_indexes] = model.predict_deltas(feature_matrix(test))
            seen[test_indexes] += 1
        if not np.all(seen == 1):
            raise ValueError("Each inner row must have exactly one OOF prediction")
        for price in prices:
            chosen = choose_actions(predictions, price)
            summary = metrics_for_depths(rows, chosen)
            search.append({"alpha": alpha, "price": price, **summary,
                           "feasible": satisfies_constraints(summary, reference),
                           "depth_counts": dict(sorted(Counter(chosen).items()))})
    eligible = [r for r in search if r["feasible"]]
    if eligible:
        selected = min(eligible, key=lambda r: (r["mean_depth"], -r["mean_ap10"], r["explicit_negative_rate10"], -r["alpha"], r["price"]))
        choice = {"mode": "ridge", "alpha": selected["alpha"], "price": selected["price"]}
    else:
        choice = {"mode": "fallback50", "alpha": None, "price": None}
    static_search = [{"depth": k, **metrics_for_depths(rows, [k] * len(rows))} for k in ACTIONS]
    static_choice = next((r["depth"] for r in static_search if satisfies_constraints(r, reference)), 50)
    return {"inner_folds": [{"inner_fold": i, "test_components": f} for i, f in enumerate(folds)],
            "reference50": reference, "router_search": search, "selected_router": choice,
            "static_search": static_search, "selected_static_depth": static_choice}


def fit_selected(train, test, selection):
    choice = selection["selected_router"]
    if choice["mode"] == "fallback50":
        return [50] * len(test), None, None
    model = fit_ridge(feature_matrix(train), target_matrix(train), FEATURE_NAMES, choice["alpha"])
    predictions = model.predict_deltas(feature_matrix(test))
    return choose_actions(predictions, choice["price"]), predictions, model


def nested_cross_validate(rows, alphas=ALPHAS, prices=PRICES):
    folds = component_folds([r["component_id"] for r in rows], 6, "adaptive-depth-outer-v1")
    fold_records, selections, prediction_rows = [], [], []
    for outer_fold, test_components in enumerate(folds):
        test_set = set(test_components)
        train = [r for r in rows if r["component_id"] not in test_set]
        test = [r for r in rows if r["component_id"] in test_set]
        train_components = sorted({r["component_id"] for r in train})
        if len(train_components) != 30 or len(test_components) != 6 or len(train) != 180 or len(test) != 36:
            raise ValueError("Nested DEV folds must contain 30/6 complete components")
        selection = select_settings(train, 5, f"adaptive-depth-inner-v1:{outer_fold}", alphas, prices)
        chosen, predictions, model = fit_selected(train, test, selection)
        choice = selection["selected_router"]
        fold_records.append({"outer_fold": outer_fold, "test_components": test_components, "train_components": train_components,
                             "training_mean_target_deltas": target_matrix(train).mean(axis=0).tolist(),
                             "fitted_model": None if model is None else model.to_dict()})
        selections.append({"outer_fold": outer_fold, **selection})
        for i, (row, depth) in enumerate(zip(test, chosen)):
            deltas = None if predictions is None else {str(k): float(predictions[i, j]) for j, k in enumerate(ACTIONS)}
            utility = None if deltas is None else {str(k): deltas[str(k)] - choice["price"] * (k - 20) / 30 for k in ACTIONS}
            prediction_rows.append({"query_id": row["query_id"], "component_id": row["component_id"], "outer_fold": outer_fold,
                "selected_mode": choice["mode"], "selected_alpha": choice["alpha"], "selected_price": choice["price"],
                "chosen_depth": depth, "predicted_ap_deltas": deltas, "predicted_utilities": utility,
                "inner_selected_static_depth": selection["selected_static_depth"]})
    prediction_rows.sort(key=lambda r: r["query_id"])
    if len(prediction_rows) != len(rows) or len({r["query_id"] for r in prediction_rows}) != len(rows):
        raise ValueError("Outer predictions must cover each query exactly once")
    return fold_records, selections, prediction_rows


def policy_records(rows, predictions):
    """Realized actions plus exact, label-blind expected cost-matched control."""
    by_prediction = {r["query_id"]: r for r in predictions}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["component_id"]].append(row)
    for group in grouped.values():
        group.sort(key=lambda r: r["query_id"])
    records, components = [], []
    for policy in POLICIES:
        for component, group in sorted(grouped.items()):
            local = []
            blind_vectors = None
            if policy == "blind_matched_cost":
                outer_fold = by_prediction[group[0]["query_id"]]["outer_fold"]
                donor_components = sorted(c for c, g in grouped.items() if by_prediction[g[0]["query_id"]]["outer_fold"] == outer_fold)
                blind_vectors = [[by_prediction[r["query_id"]]["chosen_depth"] for r in grouped[c]] for c in donor_components]
                if len(blind_vectors) != 6 or any(len(v) != 6 for v in blind_vectors):
                    raise ValueError("Blind permutation requires six complete components per outer fold")
            for j, row in enumerate(group):
                prediction = by_prediction[row["query_id"]]
                if policy.startswith("original"):
                    depth = int(policy.removeprefix("original"))
                elif policy == "adaptive_depth":
                    depth = prediction["chosen_depth"]
                elif policy == "inner_selected_static":
                    depth = prediction["inner_selected_static_depth"]
                elif policy == "label_only_oracle":
                    depth = min(ACTIONS, key=lambda k: (-row["actions"][str(k)]["ap10"], k))
                else:
                    depth = mean([v[j] for v in blind_vectors])
                if blind_vectors is None:
                    action = row["actions"][str(depth)]
                    values = {metric: action[metric] for metric in ("ap10", "explicit_negative_rate10", "unjudged_rate10")}
                else:
                    values = {metric: mean([row["actions"][str(v[j])][metric] for v in blind_vectors])
                              for metric in ("ap10", "explicit_negative_rate10", "unjudged_rate10")}
                entry = {"query_id": row["query_id"], "component_id": component, "intent_id": row["intent_id"],
                         "reference_group": row["reference_group"], "outer_fold": prediction["outer_fold"],
                         "policy": policy, "logical_checks": depth, **values}
                local.append(entry); records.append(entry)
            # Average the six complete donor-vector minima. Taking the minimum
            # of expected per-wording AP would estimate a different quantity.
            worst = (min(r["ap10"] for r in local) if blind_vectors is None else
                     mean([min(row["actions"][str(vector[j])]["ap10"] for j, row in enumerate(group)) for vector in blind_vectors]))
            components.append({"component_id": component, "policy": policy,
                "mean_ap10": mean([r["ap10"] for r in local]), "worst_wording_ap10": worst,
                "explicit_negative_rate10": mean([r["explicit_negative_rate10"] for r in local]),
                "unjudged_rate10": mean([r["unjudged_rate10"] for r in local]), "mean_depth": mean([r["logical_checks"] for r in local])})
    return records, components


def quantile(sorted_values, p):
    position = (len(sorted_values) - 1) * p
    lo, hi = math.floor(position), math.ceil(position)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (position - lo)


def summarize(records, components):
    summaries = {}
    for policy in POLICIES:
        grouped = [r for r in components if r["policy"] == policy]
        # The random-assignment control has the same marginal depth histogram
        # as the adaptive policy. Per-query expected depths are fractional and
        # must not be mistaken for that realized/marginal distribution.
        cost_policy = "adaptive_depth" if policy == "blind_matched_cost" else policy
        depths = sorted(r["logical_checks"] for r in records if r["policy"] == cost_policy)
        summaries[policy] = {metric: mean([r[metric] for r in grouped]) for metric in METRICS}
        summaries[policy].update(p90_depth=quantile(depths, .9), total_logical_checks=math.fsum(depths),
            mean_image_presentations_proxy=2 * mean(depths), depth_counts=dict(sorted(Counter(depths).items())),
            distinct_chosen_depths=len(set(depths)), logical_check_reduction_vs50=1 - mean(depths) / 50)
    return summaries


def regression_diagnostics(rows, predictions, folds):
    """Descriptive OOF gain prediction error, never used for selection."""
    lookup = {r["query_id"]: r for r in rows}
    by_fold = {f["outer_fold"]: f for f in folds}
    available = [p for p in predictions if p["predicted_ap_deltas"] is not None]
    output = {}
    for j, k in enumerate(ACTIONS[1:]):
        predicted_error, zero_error, train_mean_error = [], [], []
        for prediction in available:
            row = lookup[prediction["query_id"]]
            actual = row["actions"][str(k)]["ap10"] - row["actions"]["20"]["ap10"]
            predicted_error.append((prediction["predicted_ap_deltas"][str(k)] - actual) ** 2)
            zero_error.append(actual ** 2)
            training_mean = by_fold[prediction["outer_fold"]]["training_mean_target_deltas"][j]
            train_mean_error.append((training_mean - actual) ** 2)
        mse = mean(predicted_error) if available else None
        mean_baseline = mean(train_mean_error) if available else None
        output[str(k)] = {"oof_mse": mse, "zero_gain_baseline_mse": mean(zero_error) if available else None,
                          "outer_training_mean_gain_baseline_mse": mean_baseline,
                          "relative_to_outer_training_mean_r2": None if not mean_baseline else 1 - mse / mean_baseline}
    return {"predicted_query_count": len(available), "fallback50_query_count_excluded": len(predictions) - len(available),
            "actions": output, "scope": "Descriptive pooled outer-OOF gain regression diagnostics on selected ridge models only. Fallback50 folds have no fitted gain estimator and are excluded. Not used to tune this method."}


def bootstrap(components, replicates=BOOTSTRAP_REPLICATES):
    component_ids = sorted({r["component_id"] for r in components})
    lookup = {(r["policy"], r["component_id"]): r for r in components}
    rng = random.Random(BOOTSTRAP_SEED)
    draws = [[rng.randrange(len(component_ids)) for _ in component_ids] for _ in range(replicates)]
    contrasts = {}
    for control in POLICIES:
        if control == "adaptive_depth":
            continue
        local = {}
        for metric in METRICS:
            delta = [lookup["adaptive_depth", c][metric] - lookup[control, c][metric] for c in component_ids]
            values = sorted(mean([delta[i] for i in draw]) for draw in draws)
            local[metric] = {"estimate": mean(delta), "ci95": [quantile(values, .025), quantile(values, .975)]}
        contrasts["adaptive_depth_minus_" + control] = local
    return contrasts, {"replicates": replicates, "seed": BOOTSTRAP_SEED, "sorted_component_ids": component_ids,
        "draw_indices_sha256": hashlib.sha256(json.dumps(draws, separators=(",", ":")).encode()).hexdigest(),
        "algorithm": "Python random.Random(seed); nested replicate-by-G rng.randrange(G); paired whole components",
        "quantiles": "linear interpolation at (N-1)*p for p=.025,.975",
        "scope": "Exploratory conditional intervals over fixed OOF predictions. Fitting and selection are not repeated; overlapping training folds remain dependent. No population or untouched-validation claim."}


def feasibility(summaries, contrasts):
    adaptive, ref = summaries["adaptive_depth"], summaries["original50"]
    checks = {
        "mean_depth_at_most40": adaptive["mean_depth"] <= 40 + NUMERIC_TOLERANCE,
        "mean_ap_delta50_ci_lower_above_minus_one_pp": contrasts["adaptive_depth_minus_original50"]["mean_ap10"]["ci95"][0] > -.01 + NUMERIC_TOLERANCE,
        "worst_wording_ap_at_least50_minus_one_pp": adaptive["worst_wording_ap10"] + NUMERIC_TOLERANCE >= ref["worst_wording_ap10"] - .01,
        "negative_rate_at_most50_plus_half_pp": adaptive["explicit_negative_rate10"] <= ref["explicit_negative_rate10"] + .005 + NUMERIC_TOLERANCE,
        "at_least_two_distinct_chosen_depths": adaptive["distinct_chosen_depths"] >= 2,
        "ap_delta_blind_control_ci_lower_positive": contrasts["adaptive_depth_minus_blind_matched_cost"]["mean_ap10"]["ci95"][0] > NUMERIC_TOLERANCE,
    }
    return {"conditions": checks, "all_passed": all(checks.values()), "numeric_tolerance": NUMERIC_TOLERANCE,
            "scope": "Retrospective development feasibility only; these nominal conditions do not establish a new accuracy or measured-runtime gain."}


def fit_final_and_describe_supplement(development, supplement):
    selection = select_settings(development, 6, "adaptive-depth-final-v1")
    chosen, predictions, model = fit_selected(development, supplement, selection)
    choice = selection["selected_router"]
    final = {"selection": selection, "model": None if model is None else model.to_dict(),
             "train_components": sorted({r["component_id"] for r in development}),
             "scope": "All DEV fitted model; supplementary outcomes previously observed. Not prospective validation."}
    output = []
    for i, (row, depth) in enumerate(zip(supplement, chosen)):
        output.append({"query_id": row["query_id"], "component_id": row["component_id"], "chosen_depth": depth,
                       "selected_mode": choice["mode"], "selected_alpha": choice["alpha"], "selected_price": choice["price"],
                       "predicted_ap_deltas": None if predictions is None else {str(k): float(predictions[i, j]) for j, k in enumerate(ACTIONS)}})
    policies = {f"original{k}": [k] * len(supplement) for k in ACTIONS}
    policies["adaptive_depth"] = chosen
    policies["inner_selected_static"] = [selection["selected_static_depth"]] * len(supplement)
    policies["label_only_oracle"] = [min(ACTIONS, key=lambda k: (-r["actions"][str(k)]["ap10"], k)) for r in supplement]
    summaries = {}
    for name, depths in policies.items():
        actions = [r["actions"][str(k)] for r, k in zip(supplement, depths)]
        summaries[name] = {metric: mean([a[metric] for a in actions]) for metric in ("ap10", "explicit_negative_rate10", "unjudged_rate10")}
        summaries[name]["mean_ap10"] = summaries[name].pop("ap10")
        summaries[name].update(mean_depth=mean(depths), p90_depth=quantile(sorted(depths), .9), depth_counts=dict(sorted(Counter(depths).items())))
    return final, output, {"query_count": len(supplement), "component_count": len({r["component_id"] for r in supplement}),
        "summaries": summaries, "scope": "Previously observed 96 single-wording supplementary inputs. Descriptive only, no tuning, no six-wording robustness, no fresh confirmation."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "results/adaptive_depth/protocol.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/adaptive_depth")
    args = parser.parse_args(argv)
    protocol = validate_protocol(args.protocol)  # before reading targets or fitting
    directory = args.output_dir
    development_path = directory / "development_inputs.jsonl"
    supplement_path = directory / "retrospective_supplement_inputs.jsonl"
    bound_paths = {(ROOT / source["path"]).resolve(): source["sha256"] for source in protocol["source_artifacts"]}
    for path in (development_path, supplement_path):
        if path.resolve() not in bound_paths or sha(path) != bound_paths[path.resolve()]:
            raise ValueError("Input data are not bound by the frozen protocol")
    development = sorted(read_rows(development_path), key=lambda r: r["query_id"])
    supplement = sorted(read_rows(supplement_path), key=lambda r: r["query_id"])
    validate_data(development, 216, 36)
    validate_data(supplement, 96, 96, complete_wordings=False)
    folds, selections, predictions = nested_cross_validate(development)
    records, components = policy_records(development, predictions)
    summaries = summarize(records, components)
    contrasts, bootstrap_record = bootstrap(components)
    decision = feasibility(summaries, contrasts)
    final, retrospective_predictions, retrospective = fit_final_and_describe_supplement(development, supplement)
    analysis = {
        "study": "adaptive_verification_depth_v1", "protocol_sha256": sha(args.protocol),
        "source_inputs": {str(development_path): sha(development_path), str(supplement_path): sha(supplement_path)},
        "feature_names": list(FEATURE_NAMES), "actions": list(ACTIONS),
        "development": {"query_count": 216, "component_count": 36, "summaries": summaries,
                        "contrasts": contrasts, "bootstrap": bootstrap_record, "feasibility": decision,
                        "gain_prediction_diagnostics": regression_diagnostics(development, predictions, folds)},
        "retrospective_supplement": retrospective,
        "cost_scope": {"cached_replay": True, "new_model_judgments": 0, "logical_checks": "K pointwise candidate judgments per query",
                       "image_presentations_proxy": "2*K: reference and candidate per pointwise prompt; repeated reference presentations count",
                       "actual_new_runtime_savings_measured": False, "actual_tokens_avoided_measured": False,
                       "timing": "No new model inference. CPU router fitting/replay time is not VLM verification latency.",
                       "p90_blind_scope": "Exact blind random assignment has the same marginal depth histogram and p90 as the adaptive action allocation; per-query metric rows report expected depths."},
        "interpretation": "All source outcomes previously observed. Nested grouped OOF predictions are development evidence only. Known-positive AP uses incomplete public labels; unjudged candidates remain separate from explicit negatives. Label-only oracle is unavailable at inference.",
    }
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "outer_folds.json", folds)
    write_json(directory / "inner_selection.json", selections)
    write_rows(directory / "nested_cv_predictions.jsonl", predictions)
    write_json(directory / "final_model.json", final)
    write_rows(directory / "retrospective_predictions.jsonl", retrospective_predictions)
    write_rows(directory / "component_metrics.jsonl", components)
    with (directory / "per_query_policy_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    write_json(directory / "analysis.json", analysis)
    print(json.dumps({"analysis": str(directory / "analysis.json"), "feasibility_passed": decision["all_passed"],
                      "adaptive_mean_depth": summaries["adaptive_depth"]["mean_depth"]}, indent=2))


if __name__ == "__main__":
    main()
