#!/usr/bin/env python3
"""Recompute the reported metrics and decision gates using the bundled scores."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

import analyze_breadth_fresh as supplement
import analyze_candidate_breadth as breadth
import analyze_gca_development as gca
import analyze_heldout_full as heldout
from budgeted_cir import CachedQuery, aggregate_intents, paired_group_bootstrap, rerank, summarize


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_hash(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Cached evidence or source changed: {path}")


def check(actual, expected, name):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{name}: result keys differ")
        for key in expected:
            check(actual[key], expected[key], f"{name}.{key}")
        return
    if isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"{name}: result lengths differ")
        for index, (got, want) in enumerate(zip(actual, expected)):
            check(got, want, f"{name}[{index}]")
        return
    matches = (
        math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10)
        if isinstance(expected, float)
        else actual == expected
    )
    if not matches:
        raise ValueError(f"{name}: recomputed {actual!r}, recorded {expected!r}")


def reproduce_allocation(study, output):
    source = RESULTS / study
    cache = source / "model_scores.jsonl"
    saved = read_json(source / "policy_comparison.json")
    verify_hash(cache, saved["cache_sha256"])
    replay_path = output / "policy_comparison.json"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_policy_replay.py"),
         "--cache", str(cache), "--output", str(replay_path),
         "--expected-wordings", "6", "--random-seeds", "10",
         "--bootstrap", "2000", "--seed", "586", "--rechecks", "10"],
        check=True, stdout=subprocess.DEVNULL,
    )
    replay = read_json(replay_path)
    for key in ("query_count", "policies", "comparisons"):
        check(replay[key], saved[key], f"{study}.{key}")
    recorded = read_json(source / "analysis_summary.json")
    for policy, result in recorded["policies"].items():
        replayed = replay["policies"][policy]
        check(replayed["summary"],
              {key: result[key] for key in replayed["summary"]}, f"{study}.{policy}")
    if study == "heldout_full":
        decision = heldout.frozen_decision(replay["comparisons"])
        check(decision, recorded["frozen_primary_decision"], "heldout decision")
        primary = recorded["primary_contrasts"]
        check({key: replay["comparisons"][key] for key in primary}, primary, "heldout contrasts")
        costs = {}
        for control, reference in recorded["secondary_cost_comparisons"].items():
            costs[control] = {
                metric: paired_group_bootstrap(replay["policies"]["disagreement"]["intent_metrics"],
                                               replay["policies"][control]["intent_metrics"],
                                               metric, 2000, 586)
                for metric in ("mean_ap10", "worst_wording_ap10")
            }
            check(costs[control], reference["contrasts"], f"heldout cost versus {control}")
        write_json(output / "secondary_cost_contrasts.json", costs)
        write_json(output / "primary_decision.json", decision)
    else:
        posthoc = {
            metric: paired_group_bootstrap(replay["policies"]["disagreement"]["intent_metrics"],
                                           replay["policies"]["original"]["intent_metrics"],
                                           metric, 2000, 586)
            for metric in ("mean_ap10", "worst_wording_ap10")
        }
        check(posthoc, read_json(source / "posthoc_cost_comparison.json")["contrasts"],
              "development post-hoc cost")
        write_json(output / "posthoc_cost_contrasts.json", posthoc)


def reproduce_breadth(output):
    source = RESULTS / "breadth_development"
    recorded = read_json(source / "analysis_summary.json")
    baseline = RESULTS / "development_full/model_scores.jsonl"
    novel = source / "novel_scores.jsonl"
    verify_hash(baseline, recorded["old_development_cache_sha256"])
    verify_hash(novel, recorded["new_score_cache_sha256"])
    queries = [CachedQuery.from_mapping(row) for row in read_jsonl(baseline)]
    expanded = breadth.keyed(read_jsonl(source / "coverage/top100_manifest.jsonl"))
    new = breadth.keyed(read_jsonl(novel))
    if {q.query_id for q in queries} != set(expanded) or set(expanded) != set(new):
        raise ValueError("Development breadth query identities differ")
    metrics = defaultdict(dict)
    expanded_rankings = {}
    for q in queries:
        candidate_ids = expanded[q.query_id]["candidate_ids"][:50]
        new_row = new[q.query_id]
        if candidate_ids[:20] != list(q.candidate_ids) or new_row["candidate_ids"] != candidate_ids[20:]:
            raise ValueError(f"Development breadth candidates differ for {q.query_id}")
        scores = [row[0] for row in q.scores] + new_row["scores"]
        rankings = {
            "retrieval20": list(q.candidate_ids),
            "original20": list(rerank(q, "original").ranking),
            "disagreement50": list(rerank(q, "disagreement").ranking),
            "retrieval50": candidate_ids,
            "original50": supplement.rank_original(candidate_ids, scores),
        }
        for policy, ranking in rankings.items():
            pool = candidate_ids if policy in ("retrieval50", "original50") else q.candidate_ids
            metrics[policy][q.query_id] = breadth.metrics(ranking, pool, q.positives, q.negatives)
        expanded_rankings[q.query_id] = {
            "query_id": q.query_id, "candidate_ids": candidate_ids,
            "original_scores": scores, "rankings": rankings,
        }
    families = {policy: aggregate_intents(queries, rows) for policy, rows in metrics.items()}
    summaries = {policy: summarize(rows) for policy, rows in families.items()}
    contrasts = {
        f"original50_minus_{control}": {
            metric: paired_group_bootstrap(families["original50"], families[control], metric, 2000, 586)
            for metric in ("mean_ap10", "worst_wording_ap10")
        }
        for control in ("original20", "disagreement50")
    }
    primary = contrasts["original50_minus_original20"]
    checks = {
        "mean_point_gain_at_least_one_pp": primary["mean_ap10"]["difference"] >= .01,
        "worst_wording_point_not_lower": primary["worst_wording_ap10"]["difference"] >= 0,
        "mean_nominal_ci_lower_strictly_positive": primary["mean_ap10"]["ci95"][0] > 0,
    }
    result = {"summaries": summaries, "contrasts": contrasts, "advancement_gate_checks": checks,
              "advancement_gate_met": all(checks.values())}
    for key, value in result.items():
        check(value, recorded[key], f"breadth development.{key}")
    write_json(output / "analysis.json", result)
    breadth.make_figure(output, summaries, contrasts)
    return expanded_rankings


def reproduce_supplement(output):
    source = RESULTS / "breadth_fresh"
    recorded = read_json(source / "analysis_summary.json")
    cache = source / "model_scores.jsonl"
    verify_hash(cache, recorded["scores_sha256"])
    metrics = defaultdict(dict)
    for row in sorted(read_jsonl(cache), key=lambda row: row["query_id"]):
        ids, scores = row["candidate_ids"], row["scores"]
        positive, negative = set(row["positives"]), set(row["negatives"])
        rankings = {
            "retrieval20": ids[:20],
            "original20": supplement.rank_original(ids[:20], scores[:20]),
            "original50": supplement.rank_original(ids, scores),
        }
        for policy, ranking in rankings.items():
            pool = ids if policy == "original50" else ids[:20]
            row_metrics = supplement.ranking_metrics(ranking, pool, positive, negative)
            row_metrics["mean_ap10"] = row_metrics.pop("ap10")
            metrics[policy][row["query_id"]] = {**row_metrics, "reference_group": row["component_id"]}
    summaries = {}
    for policy, queries in metrics.items():
        rows = list(queries.values())
        summaries[policy] = {
            name: statistics.mean(row[name] for row in rows)
            for name in rows[0] if name != "reference_group"
        }
    contrast = paired_group_bootstrap(metrics["original50"], metrics["original20"], "mean_ap10", 2000, 586)
    contrast["inputs"] = contrast.pop("intents")
    checks = {
        "mean_point_gain_at_least_one_pp": contrast["difference"] >= .01,
        "mean_nominal_ci_lower_strictly_positive": contrast["ci95"][0] > 0,
    }
    result = {"summaries": summaries, "original50_minus_original20": {"mean_ap10": contrast},
              "primary_criterion_checks": checks, "primary_criterion_met": all(checks.values())}
    for key, value in result.items():
        check(value, recorded[key], f"breadth supplement.{key}")
    write_json(output / "analysis.json", result)


def reproduce_gca(output, pointwise):
    source = RESULTS / "gca_development"
    recorded = read_json(source / "analysis_summary.json")
    cache = source / "setwise_scores.jsonl"
    verify_hash(cache, recorded["merged_cache_sha256"])
    public = breadth.keyed(read_jsonl(RESULTS / "breadth_development/coverage/top100_manifest.jsonl"))
    manifest = read_json(source / "manifest.json")
    reused = set(manifest["reused_pilot_query_ids"])
    observations = defaultdict(dict)
    for row in read_jsonl(cache):
        observations[row["query_id"]][row["group_id"], row["order"]] = row
    metadata, metric_rows = [], []
    accepted = 0
    for row in manifest["queries"]:
        plan = gca.GCAPlan.from_mapping(row)
        qid = plan.query_id
        query = public[qid]
        info = {**{k: query[k] for k in ("query_id", "intent_id", "component_id", "reference_group")},
                "is_reused_pilot": qid in reused}
        metadata.append(info)
        local = observations[qid]
        evidence = {
            group.group_id: {
                "query_id": qid, "group_id": group.group_id,
                "observations": [
                    {**local[group.group_id, order], **local[group.group_id, order]["result"]}
                    for order in ("forward", "reverse")
                ],
            }
            for group in plan.groups
        }
        result = gca.apply_evidence(plan, evidence)
        if len(local) != 6 or not result["evidence_complete"]:
            raise ValueError(f"Missing setwise observations for {qid}")
        accepted += sum(item["accepted"] for item in result["decisions"])
        rankings = {"gca": result["ranking"], **gca.actual_controls(plan, pointwise[qid], query)}
        for mode in ("agreement_required", "forward_only", "reverse_only"):
            rankings[mode] = gca.ablation_ranking(plan, local, mode)["ranking"]
        positive, negative = set(query["positives"]), set(query["negatives"])
        metric_rows.extend({**info, "policy": policy, **gca.metrics(ranking, positive, negative)}
                           for policy, ranking in rankings.items())
    summaries, contrasts, bootstrap = {}, {}, {}
    for cohort, seed in gca.COHORT_SEEDS.items():
        selected = [row for row in metadata if cohort == "all216" or not row["is_reused_pilot"]]
        units = gca.validate_units(selected, *gca.EXPECTED_COHORTS[cohort])
        selected_ids = {row["query_id"] for row in selected}
        rows = [row for row in metric_rows if row["query_id"] in selected_ids]
        summaries[cohort], values, _ = gca.component_statistics(rows, units)
        contrasts[cohort], bootstrap[cohort] = gca.paired_contrasts(summaries[cohort], values, units, seed)
    result = {"summaries": summaries, "contrasts": contrasts, "bootstrap": bootstrap,
              "progression_gate": gca.progression_gate(summaries, contrasts),
              "accepted_replacements": accepted}
    for key, value in result.items():
        check(value, recorded[key], f"GCA.{key}")
    write_json(output / "analysis.json", result)
    gca.csv_write(output / "per_query_policy_metrics.csv", metric_rows)


def reproduce_adaptive(output):
    source = RESULTS / "adaptive_depth"
    protocol = source / "protocol.json"
    verify_hash(protocol, protocol.with_suffix(".sha256").read_text().split()[0])
    recorded = read_json(source / "analysis.json")
    with tempfile.TemporaryDirectory(prefix="cir-depth-") as directory:
        stage = Path(directory)
        shutil.copytree(ROOT / "src", stage / "src", ignore=shutil.ignore_patterns("__pycache__"))
        for artifact in read_json(protocol)["source_artifacts"]:
            relative = Path(artifact["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Expected repository-relative adaptive artifact: {relative}")
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
        work = stage / "results/adaptive_depth"
        for path in (protocol, protocol.with_suffix(".sha256")):
            shutil.copyfile(path, work / path.name)
        subprocess.run([sys.executable, str(stage / "scripts/evaluate_adaptive_depth.py")],
                       cwd=stage, check=True, stdout=subprocess.DEVNULL)
        result = read_json(work / "analysis.json")
        for key in ("development", "retrospective_supplement"):
            check(result[key], recorded[key], f"adaptive depth.{key}")
        result["source_inputs"] = {
            str(Path(path).relative_to(stage)): digest
            for path, digest in result["source_inputs"].items()
        }
        write_json(output / "analysis.json", result)
        for name in ("outer_folds.json", "inner_selection.json", "nested_cv_predictions.jsonl",
                     "final_model.json", "retrospective_predictions.jsonl", "component_metrics.jsonl",
                     "per_query_policy_metrics.csv"):
            shutil.copyfile(work / name, output / name)


def main():
    studies = ("development_full", "heldout_full", "breadth_development", "breadth_fresh",
               "gca_development", "adaptive_depth")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=studies, action="append", help="repeat to select multiple studies")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced",
                        help="new directory for recomputed artifacts")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    selected = args.study or studies
    pointwise = None
    for study in studies:
        if study not in selected:
            continue
        directory = output / study
        directory.mkdir()
        if study in ("development_full", "heldout_full"):
            reproduce_allocation(study, directory)
        elif study == "breadth_development":
            pointwise = reproduce_breadth(directory)
        elif study == "breadth_fresh":
            reproduce_supplement(directory)
        elif study == "gca_development":
            if pointwise is None:
                path = RESULTS / "breadth_development/rankings.jsonl"
                pointwise = breadth.keyed(read_jsonl(path))
            reproduce_gca(directory, pointwise)
        else:
            reproduce_adaptive(directory)
        print(f"{study}: reproduced and matched the reference results", flush=True)


if __name__ == "__main__":
    main()
