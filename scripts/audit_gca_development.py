#!/usr/bin/env python3
"""Independent standard-library audit of the complete216-query GCA development run.

This NEW auditor imports no controller, scorer, shared collector I/O or analyzer.
It distinguishes default-ASCII controller IDs from UTF-8 collector fingerprints,
tracks reused pilot evidence, and writes only its own independent audit report.
No neural model is loaded and no outcome-dependent configuration is selected.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LABELS = tuple("ABCDEFGHI") + ("U",)
ORDERS = ("forward", "reverse")
SLOTS = (1, 5, 10)
VERSION = "gca-fixed-groups-v1"
ABSTAIN = "<abstain>"


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def number(value, name):
    require(not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value), f"{name}: expected finite number")
    return float(value)


def integer(value, name, minimum=0):
    require(not isinstance(value, bool) and isinstance(value, int) and value >= minimum,
            f"{name}: expected integer >= {minimum}")
    return value


def close(actual, expected, name, tolerance=1e-10):
    require(abs(number(actual, name) - number(expected, name)) <= tolerance,
            f"{name}: {actual!r} differs from {expected!r}")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def controller_fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def collector_fingerprint(value):
    """Match the frozen loader's UTF-8 convention, not controller context IDs."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def decode(text):
    return json.loads(text, object_pairs_hook=unique_object,
                      parse_constant=lambda value: (_ for _ in ()).throw(AuditError(f"Nonfinite JSON {value}")))


def rows(path):
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                yield decode(line)


def keyed(values, fields):
    result = {}
    for value in values:
        key = tuple(value[field] for field in fields)
        require(key not in result, f"Duplicate identity {key}")
        result[key] = value
    return result


def smart_grid(width, height, minimum=200704, maximum=401408):
    """Independently reproduce the pinned Qwen image-size policy, not inference."""
    integer(width, "source width", 1); integer(height, "source height", 1)
    require(max(width, height) / min(width, height) <= 200, "Unsupported source aspect ratio")
    factor = 28
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > maximum:
        scale = math.sqrt(height * width / maximum)
        h, w = max(factor, math.floor(height / scale / factor) * factor), max(factor, math.floor(width / scale / factor) * factor)
    elif h * w < minimum:
        scale = math.sqrt(minimum / (height * width))
        h, w = math.ceil(height * scale / factor) * factor, math.ceil(width * scale / factor) * factor
    return [1, h // 14, w // 14]


def prompt_text(context, prompt):
    """Render the pinned local Qwen no-tools/no-video template independently."""
    image = "<|vision_start|><|image_pad|><|vision_end|>"
    user = "Reference image:" + image
    for label in LABELS[:-1]:
        user += f"Candidate {label}:" + image
    user += ("ORIGINAL modification instruction: " + context["instruction"]
             + "\nChoose the candidate best satisfying the complete request. "
               "Answer exactly A, B, C, D, E, F, G, H, I, or U.")
    return ("<|im_start|>system\n" + prompt["system_prompt"] + "<|im_end|>\n"
            + "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n")


def score_check(result, expected_map, expected_grids, token_ids, expected_prompt_sha, cap=8192):
    for field in ("label_logits", "label_logprobs", "label_probabilities", "label_token_ids"):
        require(set(result.get(field, {})) == set(LABELS), f"Missing ten actual supports in {field}")
    require(result["candidate_label_map"] == expected_map, "Result A–I identities changed")
    require(result["label_token_ids"] == token_ids, "Recorded token IDs do not match pinned tokenizer vocabulary")
    logits = {key: number(result["label_logits"][key], "label logit") for key in LABELS}
    logs = {key: number(result["label_logprobs"][key], "label log probability") for key in LABELS}
    norm = number(result["full_vocab_logsumexp"], "vocabulary logsumexp")
    for key in LABELS:
        require(logs[key] <= 1e-5, "Positive log probability")
        close(logs[key], logits[key] - norm, "Actual full-vocabulary normalization", 2e-5)
    peak = max(logits.values())
    weights = {key: math.exp(logits[key] - peak) for key in LABELS}
    denominator = math.fsum(weights.values())
    probs = {key: weights[key] / denominator for key in LABELS}
    for key in LABELS:
        close(result["label_probabilities"][key], probs[key], "Conditional probability", 1e-6)
    mass = math.fsum(math.exp(value) for value in logs.values())
    close(result["label_mass"], mass, "Full-vocabulary allowed-label mass", 1e-6)
    require(0 <= mass <= 1 + 1e-5, "Label mass outside probability bounds")
    require(result["label"] in LABELS and logits[result["label"]] == peak, "Recorded label is not a label-logit argmax")
    greedy = integer(result["greedy_token_id"], "Global greedy token")
    greedy_logit = number(result["greedy_logit"], "Global greedy logit")
    require(greedy_logit >= peak - 2e-5, "Actual vocabulary argmax is below an allowed label")
    close(result["greedy_logprob"], greedy_logit - norm, "Global greedy log probability", 2e-5)
    require(result["greedy_logprob"] <= 1e-5, "Positive global greedy log probability")
    allowed = greedy in token_ids.values()
    require(result["greedy_is_allowed"] is allowed, "Invalid global greedy-membership flag")
    if allowed:
        label = next(key for key, value in token_ids.items() if value == greedy)
        close(greedy_logit, logits[label], "Allowed global greedy support", 2e-5)
        require(result["greedy_token"] == label, "Allowed greedy token decoding changed")
    passed = mass >= .9 and allowed
    require(result["format_guard_passed"] is passed, "Format guard must combine actual mass and global greedy membership")
    require(result["image_count"] == 10 and result["image_grid_thw"] == expected_grids,
            "Actual ten-image grids disagree with pinned image dimensions/resizing")
    require(result["spatial_merge_size"] == 2, "Spatial merge policy changed")
    visual = []
    for grid in expected_grids:
        require(len(grid) == 3 and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in grid),
                "Malformed image grid")
        require(math.prod(grid) % 4 == 0, "Image grid does not merge into whole visual tokens")
        visual.append(math.prod(grid) // 4)
    require(result["visual_tokens_per_image"] == visual and result["visual_tokens"] == sum(visual),
            "Recorded visual-token budgets disagree with actual ten grids")
    tokens = integer(result["input_tokens"], "Actual input-token count", 1)
    require(sum(visual) < tokens <= cap, "Input-token budget exceeded or omits visual context")
    require(result["actual_prompt_sha256"] == expected_prompt_sha, "Actual rendered prompt differs from independent rendering")
    require(result["scoring_position"] == "first answer token after generation prefix"
            and result["top_logprobs_truncation"] is False, "Not a full first-answer readout")
    return probs, passed


def pool_group(group, observations, minimum_margin=0):
    require(set(observations) == set(ORDERS), "Missing/malformed comparative evidence is not an abstention")
    values = {cid: [] for cid in [group["incumbent_id"], *group["challenger_ids"], ABSTAIN]}
    format_pass = True
    for order in ORDERS:
        probabilities, passed = observations[order]
        format_pass = format_pass and passed
        for label, cid in zip(LABELS[:-1], group["orders"][order]):
            values[cid].append(probabilities[label])
        values[ABSTAIN].append(probabilities["U"])
    scores = {key: math.fsum(value) / 2 for key, value in values.items()}
    if not format_pass:
        return None, "answer_format_guard", scores
    top = max(scores.values())
    winners = [key for key, value in scores.items() if value == top]
    if len(winners) != 1:
        return None, "pooled_tie", scores
    winner = winners[0]
    margin = sorted(scores.values(), reverse=True)[0] - sorted(scores.values(), reverse=True)[1]
    if winner == ABSTAIN:
        return None, "abstain_choice", scores
    if winner == group["incumbent_id"]:
        return None, "incumbent_choice", scores
    if margin < minimum_margin:
        return None, "low_pooled_margin", scores
    return winner, "unique_pooled_challenger", scores


def metrics(ranking, positives, negatives):
    positives, negatives = set(positives), set(negatives)
    require(positives and not positives & negatives, "Invalid public relevance sets")
    hits, total = 0, 0.
    for position, cid in enumerate(ranking[:10], 1):
        if cid in positives:
            hits += 1
            total += hits / position
    return {"ap10": total / min(10, len(positives)),
            "explicit_negative_rate10": sum(cid in negatives for cid in ranking[:10]) / 10,
            "unjudged_rate10": sum(cid not in positives | negatives for cid in ranking[:10]) / 10}


POLICIES = ("gca", "original20", "original44", "original50", "same_slot_pointwise44",
            "agreement_required", "forward_only", "reverse_only", "rank_fusion")
COHORT_SEEDS = {"all216": 58620261123, "exclude_pilot204": 58620261124}
BOOTSTRAP_REPLICATES = 10000
GATE_TOLERANCE = 1e-12
MODEL_PROFILE = ("model_id", "model_path", "model_revision", "dtype", "attention_implementation",
                 "min_pixels", "max_pixels", "seed", "model_files", "packages", "max_input_tokens", "batch_size",
                 "system_prompt", "labels", "min_label_mass", "scorer_sha256", "frozen_loader_sha256",
                 "format_guard_requires_allowed_global_greedy", "images_per_context")


def independent_plan(qid, candidate_ids, anchor_scores):
    ids = list(candidate_ids)
    require(len(ids) == len(set(ids)) == 44 and len(anchor_scores) == 20,
            "The declared method requires exactly44 unique candidates and20 anchor scores")
    scores = [number(value, "Original anchor score") for value in anchor_scores]
    require(all(0 <= value <= 1 for value in scores), "Invalid pointwise anchor probability")
    baseline = [ids[i] for i in sorted(range(20), key=lambda i: (-scores[i], i))] + ids[20:]
    groups = []
    for index, slot in enumerate(SLOTS):
        gid = f"g{index}"
        incumbent, challengers = baseline[slot - 1], ids[20 + index * 8:28 + index * 8]
        candidates = [incumbent, *challengers]
        forward = sorted(candidates, key=lambda cid: (hashlib.sha256(f"gca-order-v1:{qid}:{gid}:{cid}".encode()).hexdigest(), cid))
        groups.append({"group_id": gid, "incumbent_slot": slot, "incumbent_id": incumbent,
                       "challenger_ids": challengers, "candidate_ids": candidates,
                       "orders": {"forward": forward, "reverse": forward[::-1]}})
    return {"version": VERSION, "query_id": qid, "candidate_ids": ids, "anchor_scores": scores,
            "baseline_ranking": baseline, "groups": groups,
            "config": {"order_seed": "gca-order-v1", "min_label_mass": .9,
                       "min_score_margin": 0., "include_third_order": False}}


def independent_context(plan, group, order):
    layout = group["orders"][order]
    context = {"query_id": plan["query_id"], "group_id": group["group_id"],
               "incumbent_id": group["incumbent_id"], "incumbent_slot": group["incumbent_slot"],
               "challenger_ids": group["challenger_ids"], "order": order,
               "candidate_order": layout, "candidate_label_map": dict(zip(LABELS[:-1], layout))}
    return {**context, "context_id": controller_fingerprint({"version": VERSION, **context})}


def canonical_argmax(group, order, probabilities):
    require(set(probabilities) == set(LABELS), "Incomplete observed choice distribution")
    top = max(probabilities.values())
    mapping = dict(zip(LABELS[:-1], group["orders"][order]))
    return {ABSTAIN if label == "U" else mapping[label]
            for label, value in probabilities.items() if value == top}


def group_choice(group, observations, policy):
    """One-order policies read one actual order, never fabricate another one."""
    if policy == "gca":
        return pool_group(group, observations)
    if policy in ("forward_only", "reverse_only"):
        order = "forward" if policy == "forward_only" else "reverse"
        probabilities, format_pass = observations[order]
        if not format_pass:
            return None, "answer_format_guard", {}
        winners = canonical_argmax(group, order, probabilities)
    elif policy == "agreement_required":
        require(set(observations) == set(ORDERS), "Agreement needs both actual orders")
        if not all(observations[order][1] for order in ORDERS):
            return None, "answer_format_guard", {}
        first = canonical_argmax(group, "forward", observations["forward"][0])
        second = canonical_argmax(group, "reverse", observations["reverse"][0])
        if first != second:
            return None, "order_disagreement", {}
        winners = first
    else:
        raise AuditError(f"Unknown comparative policy {policy}")
    if len(winners) != 1:
        return None, "choice_tie", {}
    winner = next(iter(winners))
    if winner == ABSTAIN:
        return None, "abstain_choice", {}
    if winner == group["incumbent_id"]:
        return None, "incumbent_choice", {}
    return winner, "unique_actual_order_challenger" if policy != "agreement_required" else "agreed_challenger", {}


def comparative_ranking(plan, observations, policy):
    ranking, decisions = list(plan["baseline_ranking"]), []
    for group in plan["groups"]:
        evidence = observations[group["group_id"]]
        winner, reason, pooled = group_choice(group, evidence, policy)
        if winner is not None:
            require(winner in group["challenger_ids"], "An admitted image is not in its own group")
            i, j = group["incumbent_slot"] - 1, plan["candidate_ids"].index(winner)
            require(ranking[i] == group["incumbent_id"] and ranking[j] == winner,
                    "A swap would displace an image other than the one actually compared")
            ranking[i], ranking[j] = ranking[j], ranking[i]
        decisions.append({"group_id": group["group_id"], "winner": winner, "reason": reason, "pooled": pooled})
    require(len(ranking) == len(set(ranking)) == 44 and set(ranking) == set(plan["candidate_ids"]),
            "Comparative output is not a full44-image permutation")
    return ranking, decisions


def pointwise_rankings(plan, full_ids, original_scores):
    require(len(full_ids) == len(original_scores) == 50 and full_ids[:44] == plan["candidate_ids"]
            and original_scores[:20] == plan["anchor_scores"], "Cached control identities/anchor values differ")
    scores = [number(value, "Control pointwise score") for value in original_scores]
    ranks = {"original20": list(plan["baseline_ranking"])}
    for k in (44, 50):
        ranks[f"original{k}"] = [full_ids[i] for i in sorted(range(k), key=lambda i: (-scores[i], i))]
    fixed = list(plan["baseline_ranking"])
    for group in plan["groups"]:
        choices = [group["incumbent_id"], *group["challenger_ids"]]
        winner = max(choices, key=lambda cid: (scores[full_ids.index(cid)], cid == group["incumbent_id"], -full_ids.index(cid)))
        if winner != group["incumbent_id"]:
            i, j = group["incumbent_slot"] - 1, plan["candidate_ids"].index(winner)
            fixed[i], fixed[j] = fixed[j], fixed[i]
    ranks["same_slot_pointwise44"] = fixed
    p0_order = sorted(range(44), key=lambda i: (-scores[i], i))
    p0_rank = {i: rank + 1 for rank, i in enumerate(p0_order)}
    ranks["rank_fusion"] = [full_ids[i] for i in sorted(range(44), key=lambda i: (i + 1 + p0_rank[i], i))]
    return ranks


def linear_quantile(values, probability):
    require(values and 0 <= probability <= 1, "Invalid quantile request")
    ordered = sorted(number(value, "Bootstrap value") for value in values)
    position = (len(ordered) - 1) * probability
    index = math.floor(position)
    fraction = position - index
    return ordered[index] if index == len(ordered) - 1 else ordered[index] * (1 - fraction) + ordered[index + 1] * fraction


def cohort_summary(measurements, selected_ids, seed, replicates=BOOTSTRAP_REPLICATES):
    """Recompute paired component bootstrap from actual per-query metrics."""
    grouped = defaultdict(list)
    for row in measurements:
        if row["query_id"] in selected_ids:
            grouped[row["component_id"]].append(row)
    units = sorted(grouped)
    require(units, "Empty bootstrap cohort")
    unit_values = {}
    for unit in units:
        values = {}
        for policy in POLICIES:
            local = [row for row in grouped[unit] if row["policy"] == policy]
            require(len(local) == 6 and len({row["query_id"] for row in local}) == 6,
                    "Bootstrap must preserve six complete wording inputs per independent component")
            values[policy] = {"mean_ap10": math.fsum(row["ap10"] for row in local) / 6,
                              "worst_wording_ap10": min(row["ap10"] for row in local),
                              "explicit_negative_rate10": math.fsum(row["explicit_negative_rate10"] for row in local) / 6,
                              "unjudged_rate10": math.fsum(row["unjudged_rate10"] for row in local) / 6}
        unit_values[unit] = values
    fields = ("mean_ap10", "worst_wording_ap10", "explicit_negative_rate10", "unjudged_rate10")
    summaries = {policy: {field: math.fsum(unit_values[unit][policy][field] for unit in units) / len(units)
                          for field in fields} for policy in POLICIES}
    generator = random.Random(seed)
    draws = [[generator.randrange(len(units)) for _ in units] for _ in range(replicates)]
    contrasts = {}
    for other in POLICIES[1:]:
        values = {}
        for field in fields:
            differences = [unit_values[unit]["gca"][field] - unit_values[unit][other][field] for unit in units]
            sampled = [math.fsum(differences[index] for index in draw) / len(units) for draw in draws]
            values[field] = {"estimate": summaries["gca"][field] - summaries[other][field],
                             "ci95": [linear_quantile(sampled, .025), linear_quantile(sampled, .975)]}
        contrasts[f"gca_minus_{other}"] = values
    draw_hash = hashlib.sha256(json.dumps(draws, separators=(",", ":")).encode()).hexdigest()
    return summaries, contrasts, units, draw_hash


def progression_conditions(summaries, contrasts):
    full, sensitivity = summaries["all216"], summaries["exclude_pilot204"]
    difference = contrasts["all216"]["gca_minus_original50"]["mean_ap10"]
    return {
        "mean_gain_at_least_one_pp": difference["estimate"] + GATE_TOLERANCE >= .01,
        "mean_ci_lower_positive": difference["ci95"][0] > GATE_TOLERANCE,
        "mean_above_original44": full["gca"]["mean_ap10"] - full["original44"]["mean_ap10"] > GATE_TOLERANCE,
        "mean_above_same_slot_pointwise44": full["gca"]["mean_ap10"] - full["same_slot_pointwise44"]["mean_ap10"] > GATE_TOLERANCE,
        "mean_above_rank_fusion": full["gca"]["mean_ap10"] - full["rank_fusion"]["mean_ap10"] > GATE_TOLERANCE,
        "worst_at_least_original20": full["gca"]["worst_wording_ap10"] + GATE_TOLERANCE >= full["original20"]["worst_wording_ap10"],
        "negatives_no_more_than_original20": full["gca"]["explicit_negative_rate10"] <= full["original20"]["explicit_negative_rate10"] + GATE_TOLERANCE,
        "negatives_no_more_than_original50": full["gca"]["explicit_negative_rate10"] <= full["original50"]["explicit_negative_rate10"] + GATE_TOLERANCE,
        "sensitivity_mean_above_original50": sensitivity["gca"]["mean_ap10"] - sensitivity["original50"]["mean_ap10"] > GATE_TOLERANCE,
        "sensitivity_negatives_no_more_than_original20": sensitivity["gca"]["explicit_negative_rate10"] <= sensitivity["original20"]["explicit_negative_rate10"] + GATE_TOLERANCE,
    }


class AuditFiles:
    def __init__(self):
        self.hashes = {}

    def resolve(self, path):
        path = Path(path)
        return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

    def watch(self, path):
        path = self.resolve(path)
        require(path.is_file(), f"Required artifact missing: {path}")
        if path not in self.hashes:
            self.hashes[path] = sha(path)
        return path

    def load(self, path):
        return decode(self.watch(path).read_text())

    def records(self, path):
        return list(rows(self.watch(path)))

    def sources(self, items):
        seen = set()
        for item in items:
            path = self.watch(item["path"])
            require(path not in seen, f"Duplicate source path/alias: {path}")
            seen.add(path)
            require(self.hashes[path] == item["sha256"], f"Frozen source changed: {path}")
        return seen

    def finish(self):
        for path, digest in self.hashes.items():
            require(sha(path) == digest, f"Artifact changed during the independent audit: {path}")


def verify_analysis_plan(plan):
    require(tuple(plan["policies"]) == POLICIES, "Declared policy set/order differs")
    require(plan["bootstrap"]["replicates"] == BOOTSTRAP_REPLICATES
            and plan["bootstrap"]["paired_shared_index_matrix"] is True
            and plan["bootstrap"]["percentiles"] == [.025, .975], "Bootstrap plan changed")
    for cohort, seed in COHORT_SEEDS.items():
        count = 216 if cohort == "all216" else 204
        groups = count // 6
        require(plan["cohorts"][cohort] == {"inputs": count, "families": groups,
                "reference_components": groups, "bootstrap_seed": seed}, "Fixed cohort/seed differs")
    advancement = plan["advancement"]
    require(advancement["numeric_tolerance"] == GATE_TOLERANCE and advancement["all_conditions_required"] is True
            and advancement["all216"]["gca_minus_original50_mean_minimum"] == .01
            and advancement["point_guards_are_formal_noninferiority_or_safety"] is False, "Fixed advancement rule changed")
    require(plan["main_method"]["config"] == {"order_seed": "gca-order-v1", "min_label_mass": .9,
            "min_score_margin": 0., "include_third_order": False}, "Main method settings changed")
    require(plan["rank_fusion"]["candidate_pool"] == 44 and plan["rank_fusion"]["weights"] == [1, 1]
            and plan["rank_fusion"]["trained_or_tuned"] is False, "Prespecified Borda control changed")
    costs = {"gca": (26, 100), "agreement_required": (26, 100), "forward_only": (23, 70),
             "reverse_only": (23, 70), "original20": (20, 40), "original44": (44, 88),
             "original50": (50, 100), "same_slot_pointwise44": (44, 88), "rank_fusion": (44, 88)}
    require(plan["cost_per_query"] == {name: {"prompts": value[0], "images": value[1]} for name, value in costs.items()},
            "Declared logical costs differ, including genuine single-order cost")


def verify_model(files, directory):
    integrity = files.load(directory / "model_integrity.json")
    reference = files.load(integrity["reference_path"])
    require(integrity["status"] == "PASS" and integrity["model"] == reference["model"]
            and integrity["revision"] == reference["revision"], "Root's pre-inference checkpoint integrity record failed")
    require(files.hashes[files.resolve(integrity["reference_path"])] == integrity["reference_sha256"]
            and files.hashes[files.watch(ROOT / "scripts/verify_gca_model_integrity.py")] == integrity["verification_source_sha256"],
            "Model integrity source/checksum ancestry changed")
    expected = {item["file"]: item for item in reference["files"]}
    actual = {item["file"]: item for item in integrity["files"]}
    require(len(actual) == integrity["file_count"] == 14 and set(actual) == set(expected), "Incomplete checkpoint integrity file list")
    small, snapshots = [], {}
    model_path = files.resolve(integrity["model_path"])
    for name, item in actual.items():
        historical = expected[name]
        require(item["bytes"] == historical["bytes"] and item["sha256"] == historical["sha256"]
                and item["matches_historical_sha256"] is True, "Pre-inference checkpoint bytes do not match historical pins")
        path = model_path / name
        stat = path.stat()
        require(stat.st_size == item["bytes"], "Current checkpoint byte size changed")
        snapshots[path] = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
        if stat.st_size < 32 * 1024 * 1024:
            require(files.hashes[files.watch(path)] == item["sha256"], "Actual small model/template/tokenizer bytes changed")
            small.append(name)
    require(sum(item["bytes"] for item in actual.values()) == integrity["total_bytes"], "Model integrity total byte count differs")
    configuration = files.load(model_path / "config.json")
    require(configuration["vision_config"]["patch_size"] == 14
            and configuration["vision_config"]["spatial_merge_size"] == 2, "Pinned grid geometry differs")
    return model_path, small, snapshots


def verify_contract(files, directory, require_protocol=True):
    manifest = files.load(directory / "manifest.json")
    files.sources(manifest["source_artifacts"])
    plan = files.load(directory / "analysis_plan.json")
    verify_analysis_plan(plan)
    protocol, digest = None, None
    if require_protocol:
        protocol_path = files.watch(directory / "protocol.json")
        digest = files.hashes[protocol_path]
        require(files.watch(directory / "protocol.sha256").read_text().split()[0] == digest, "Protocol sidecar differs")
        protocol = files.load(protocol_path)
        bound = files.sources(protocol["source_artifacts"])
        required = [Path(__file__), ROOT / "scripts/analyze_gca_development.py", ROOT / "src/gca_development_io.py",
                    ROOT / "src/grouped_setwise_admission.py", ROOT / "src/gca_verifier.py",
                    ROOT / "scripts/run_gca_development.py", ROOT / "scripts/run_local_verifier.py",
                    ROOT / "scripts/merge_gca_development.py", ROOT / "results/breadth_development/rankings.jsonl",
                    directory / "manifest.json", directory / "inputs.jsonl", directory / "all_images.json",
                    directory / "analysis_plan.json", directory / "model_integrity.json",
                    ROOT / "tests/test_gca_development_audit.py"]
        require({files.resolve(path) for path in required} <= bound, "Protocol omits required auditor/analysis/method/input/model sources")
    original_rows = keyed(files.records(ROOT / "results/development_full/model_scores.jsonl"), ("query_id",))
    coverage_rows = keyed(files.records(ROOT / "results/breadth_development/coverage/top100_manifest.jsonl"), ("query_id",))
    breadth_rows = keyed(files.records(ROOT / "results/breadth_development/rankings.jsonl"), ("query_id",))
    require(len(original_rows) == 216 and set(original_rows) == set(coverage_rows) == set(breadth_rows), "Incomplete or misaligned original DEV caches")
    qids = sorted(key[0] for key in original_rows)
    pilot_manifest = files.load(ROOT / "results/gca_smoke/manifest.json")
    reused = sorted(pilot_manifest["query_ids"])
    family_order = sorted({row["intent_id"] for row in original_rows.values()},
                          key=lambda name: (hashlib.sha256(("aca-smoke-v1:" + name).encode()).hexdigest(), name))[:2]
    require(reused == sorted(qid for qid in qids if original_rows[qid,]["intent_id"] in family_order), "Reused pilot selection changed")
    require(manifest["split"] == "development" and manifest["query_count"] == 216 and manifest["family_count"] == 36
            and manifest["expected_judgments"] == 1296 and manifest["new_query_count"] == 204
            and manifest["new_contexts"] == 1224 and manifest["reused_contexts"] == 72
            and manifest["reused_pilot_query_ids"] == reused, "Central study counts/reuse changed")
    plans, contexts, metadata, wanted_paths = {}, [], {}, set()
    actual_plans = keyed(manifest["queries"], ("query_id",))
    require(set(actual_plans) == set(original_rows), "Manifest does not contain exactly all216 plans")
    family_components = defaultdict(set)
    component_families = defaultdict(set)
    for qid in qids:
        old, source, pointwise = original_rows[qid,], coverage_rows[qid,], breadth_rows[qid,]
        require(source["split"] == "development" and source["candidate_ids"][:20] == old["candidate_ids"], "Wrong split/anchor candidate IDs")
        scores = [value[0] for value in old["scores"]]
        rebuilt = independent_plan(qid, source["candidate_ids"][:44], scores)
        require(pointwise["candidate_ids"] == source["candidate_ids"][:50]
                and pointwise["original_scores"][:20] == scores, "Pointwise control identities/anchor values differ")
        metadata[qid] = {field: source[field] for field in ("intent_id", "reference_group", "component_id")}
        metadata[qid]["is_reused_pilot"] = qid in reused
        family_components[source["intent_id"]].add(source["component_id"])
        component_families[source["component_id"]].add(source["intent_id"])
        compare = {**rebuilt, **{field: source[field] for field in ("intent_id", "reference_group", "component_id",
                   "reference_signature", "reference_image", "instruction", "positives", "negatives")}}
        require(actual_plans[qid,] == compare, "Plan differs from independent hash/group/cache/annotation reconstruction")
        plans[qid] = rebuilt
        for group in rebuilt["groups"]:
            for order in ORDERS:
                context = independent_context(rebuilt, group, order)
                context.update({field: source[field] for field in ("intent_id", "reference_group", "reference_signature", "reference_image", "instruction")})
                context["candidate_images"] = {cid: source["candidate_images"][cid] for cid in context["candidate_order"]}
                contexts.append(context)
                wanted_paths.update([context["reference_image"], *context["candidate_images"].values()])
    require(len(family_components) == len(component_families) == 36
            and all(len(value) == 1 for value in [*family_components.values(), *component_families.values()]),
            "Intent families and reference components are not one-to-one")
    counts = Counter(metadata[qid]["component_id"] for qid in qids)
    require(set(counts.values()) == {6}, "Missing wording rows within a component")
    actual_contexts = files.records(directory / "inputs.jsonl")
    require(actual_contexts == contexts and len(contexts) == 1296, "Central inputs are not all1296 exact canonical contexts")
    pilot_contexts = files.records(ROOT / "results/gca_smoke/inputs.jsonl")
    require(pilot_contexts == [context for context in contexts if context["query_id"] in reused], "Reused inputs were rewritten rather than preserved")
    remaining = sorted(set(qids) - set(reused), key=lambda qid: (hashlib.sha256(("gca-development-shard-v1:" + qid).encode()).hexdigest(), qid))
    assignments = [sorted(remaining[index::4]) for index in range(4)]
    require(manifest["shard_seed"] == "gca-development-shard-v1" and len(manifest["shards"]) == 4,
            "Deterministic computational sharding rule changed")
    for index, shard in enumerate(manifest["shards"]):
        require(shard["shard_id"] == index and shard["query_ids"] == assignments[index]
                and shard["query_count"] == 51 and shard["expected_judgments"] == 306, "Shard assignment/count differs")
        descriptor = files.load(shard["manifest_path"])
        files.sources(descriptor["source_artifacts"])
        require(descriptor["role"] == "gca-development-shard" and descriptor["query_ids"] == assignments[index]
                and descriptor["shard_id"] == index and files.resolve(descriptor["central_directory"]) == directory,
                "Shard descriptor identity differs")
        require(files.records(shard["inputs_path"]) == [context for context in contexts if context["query_id"] in assignments[index]],
                "Shard actual inputs differ from their canonical source subset")
    pins = files.load(directory / "all_images.json")
    require(set(pins) == wanted_paths, "Pinned actual-image coverage differs")
    gallery_path = files.watch(ROOT / "results/full_gallery/fullgallery_manifest.jsonl")
    gallery = {str(Path(row["image_path"]).resolve()): row for row in rows(gallery_path)
               if str(Path(row["image_path"]).resolve()) in wanted_paths and row.get("decoded")}
    require(set(gallery) == wanted_paths, "An intended image is not in the pinned decoded gallery")
    grids = {}
    for path in sorted(wanted_paths):
        image = files.watch(path)
        record, baseline = pins[path], gallery[path]
        require(files.hashes[image] == record["sha256"] == baseline["sha256"]
                and image.stat().st_size == record["bytes"] == baseline["bytes"]
                and record["dimensions"] == [baseline["width"], baseline["height"]], "Actual image bytes/size/dimensions changed")
        grids[path] = smart_grid(baseline["width"], baseline["height"])
    model_path, small_model_files, model_stats = verify_model(files, directory)
    prompt = files.load(ROOT / "prompts/gca_setwise_v1.json")
    require(tuple(prompt["labels"]) == LABELS and prompt["min_label_mass"] == .9, "Frozen ten-label prompt changed")
    vocabulary = files.load(model_path / "tokenizer.json")["model"]["vocab"]
    token_ids = {label: integer(vocabulary[label], "Pinned answer-token ID") for label in LABELS}
    require(len(set(token_ids.values())) == 10, "Allowed answer IDs are not distinct")
    return {"manifest": manifest, "plans": plans, "contexts": contexts, "metadata": metadata,
            "original": original_rows, "coverage": coverage_rows, "breadth": breadth_rows,
            "reused": set(reused), "pins": pins, "grids": grids, "prompt": prompt,
            "token_ids": token_ids, "analysis_plan": plan, "protocol": protocol,
            "protocol_sha256": digest, "small_model_files": small_model_files, "model_stats": model_stats}


def source_run(files, data, directory, cache_path, query_ids, is_pilot=False, shard=None):
    cache_path = files.resolve(cache_path)
    contexts = [context for context in data["contexts"] if context["query_id"] in query_ids]
    provenance = files.load(Path(str(cache_path) + ".provenance.json"))
    config, run = provenance["configuration"], provenance["run_fingerprint"]
    require(collector_fingerprint(config) == run, "Actual source configuration has an invalid UTF-8 fingerprint")
    profile = files.load(ROOT / "results/gca_smoke/setwise_scores.jsonl.provenance.json")["configuration"]
    require(all(config.get(field) == profile[field] for field in MODEL_PROFILE), "Model/scorer/prompt/runtime profile differs across real source runs")
    model_path = Path(config["model_path"])
    require(all((model_path / name).is_file() and (model_path / name).stat().st_size == values["bytes"]
                for name, values in config["model_files"].items()), "Current model file-byte profile differs")
    source_descriptor = ROOT / "results/gca_smoke/manifest.json" if is_pilot else files.resolve(shard["manifest_path"])
    source_inputs = ROOT / "results/gca_smoke/inputs.jsonl" if is_pilot else files.resolve(shard["inputs_path"])
    expected_protocol = files.hashes[files.watch(ROOT / "results/gca_smoke/protocol.json")] if is_pilot else data["protocol_sha256"]
    require(config["protocol_sha256"] == expected_protocol
            and config["manifest_sha256"] == files.hashes[files.watch(source_descriptor)]
            and config["inputs_sha256"] == files.hashes[files.watch(source_inputs)]
            and config["prompt_sha256"] == files.hashes[files.watch(ROOT / "prompts/gca_setwise_v1.json")],
            "Source-run protocol/input/prompt ancestry differs")
    if is_pilot:
        old_protocol = files.load(ROOT / "results/gca_smoke/protocol.json")
        files.sources(old_protocol["source_artifacts"])
        script = ROOT / "scripts/run_gca_setwise_pilot.py"
    else:
        script = ROOT / "scripts/run_gca_development.py"
        require(config["central_manifest_sha256"] == files.hashes[files.watch(directory / "manifest.json")]
                and config["shard_id"] == shard["shard_id"] and config["query_count"] == 51
                and config["expected_contexts"] == 306, "New source-run shard/central ancestry differs")
        require(config["shared_io_sha256"] == files.hashes[files.watch(ROOT / "src/gca_development_io.py")], "Actual new collector shared I/O source changed")
    for field, path in (("script_sha256", script), ("scorer_sha256", ROOT / "src/gca_verifier.py"),
                        ("frozen_loader_sha256", ROOT / "scripts/run_local_verifier.py")):
        require(config[field] == files.hashes[files.watch(path)], "Actual collection code differs from frozen source")
    paths = {path for context in contexts for path in [context["reference_image"], *context["candidate_images"].values()]}
    require(config["images"] == {path: data["pins"][path] for path in paths}, "Actual source image pins differ")
    require(config["new_pointwise_scoring_used"] is False and config["confirmatory_performance_claim"] is False,
            "Unexpected pointwise collection or confirmatory claim")
    journal_path = Path(str(cache_path) + ".judgments.jsonl")
    require(files.watch(journal_path).read_bytes().endswith(b"\n"), "Incomplete source journal tail")
    journal = files.records(journal_path)
    cached = files.records(cache_path)
    require(len(cached) == len(contexts) and cached == journal, "Incomplete or rewritten source journal/cache")
    expected_keys = [(context["query_id"], context["group_id"], context["order"]) for context in contexts]
    require([(row["query_id"], row["group_id"], row["order"]) for row in cached] == expected_keys,
            "Source journal is not the exact intended unique context sequence")
    batches = files.records(Path(str(cache_path) + ".batches.jsonl"))
    require(len(batches) == len(contexts), "Actual source batch ledger is incomplete")
    checked = {}
    for index, (context, record, batch) in enumerate(zip(contexts, cached, batches)):
        key = expected_keys[index]
        require(record["run_fingerprint"] == run and record["input_fingerprint"] == collector_fingerprint(context)
                and all(record.get(field) == value for field, value in context.items()), "Actual input identity/UTF-8 collector provenance changed")
        paths_in_order = [context["reference_image"], *(context["candidate_images"][cid] for cid in context["candidate_order"])]
        checked[key] = score_check(record["result"], context["candidate_label_map"], [data["grids"][path] for path in paths_in_order],
                                   data["token_ids"], hashlib.sha256(prompt_text(context, data["prompt"]).encode()).hexdigest())
        require(batch["run_fingerprint"] == run and batch["batch_offset"] == index
                and batch["batch_size"] == 1 and batch["image_slots"] == 10, "Actual batch identity/position/count differs")
        for field in ("input_tokens", "visual_tokens", "image_grid_thw", "spatial_merge_size"):
            require(batch[field] == record["result"][field], "Actual batch/result token or grid mismatch")
        if not is_pilot:
            require(record["batch_stats"] == batch and batch["context_key"] == list(key),
                    "New observation does not retain its atomic actual batch statistics")
        require(number(batch["gpu_forward_seconds"], "GPU-forward time") > 0
                and number(batch["preprocessing_seconds"], "Preprocessing time") >= 0, "Invalid actual batch timing")
    failures_path = Path(str(cache_path) + ".failures.jsonl")
    failures = files.records(failures_path) if failures_path.exists() else []
    require(not failures, "Recorded failed attempts require explicit additional cost review; they cannot be silently omitted")
    summary = files.load(Path(str(cache_path) + ".summary.json"))
    require(summary["event"] == "complete" and summary["run_fingerprint"] == run
            and summary["successful_contexts"] == summary["expected_contexts"] == len(contexts)
            and summary["actual_new_image_slots"] == 10 * len(contexts), "Actual source completion summary differs")
    processes_path = Path(str(cache_path) + ".processes.jsonl")
    processes = files.records(processes_path) if processes_path.exists() else []
    if not is_pilot:
        require(processes, "New collection is missing its process/resume wall-time ledger")
        process_groups = defaultdict(list)
        for process in processes:
            require(process["run_fingerprint"] == run, "A foreign process is present in the source runtime ledger")
            process_groups[process["process_id"]].append(process)
        for records in process_groups.values():
            require(records[0]["event"] == "start" and records[-1]["event"] in {"complete", "failed"},
                    "Incomplete process interval or missing start in runtime ledger")
        require(any(row["event"] == "complete" for row in processes), "No completed real source process")
    intervals = [number(row["wall_seconds"], "Process wall interval") for row in processes if row["event"] in {"complete", "failed"}]
    require(all(value >= 0 for value in intervals), "Negative process wall interval")
    runtime = {"contexts": len(cached), "image_presentations": len(cached) * 10,
               "input_tokens": sum(batch["input_tokens"] for batch in batches),
               "visual_tokens": sum(batch["visual_tokens"] for batch in batches),
               "gpu_forward_seconds": math.fsum(batch["gpu_forward_seconds"] for batch in batches),
               "preprocessing_seconds": math.fsum(batch["preprocessing_seconds"] for batch in batches),
               "peak_memory_allocated_bytes": max(batch["peak_memory_allocated_bytes"] for batch in batches),
               "peak_memory_reserved_bytes": max(batch["peak_memory_reserved_bytes"] for batch in batches),
               "process_wall_seconds": math.fsum(intervals) if processes else number(summary["wall_seconds"], "Pilot process wall time"),
               "resumed": bool(summary.get("resumed_before_this_process")), "recorded_failures": 0}
    return {"cache_path": str(cache_path), "origin": "pilot" if is_pilot else "new", "run_fingerprint": run,
            "configuration": config, "summary": summary, "processes": processes, "runtime": provenance.get("runtime"),
            "runtime_totals": runtime, "records": cached, "checked": checked}


def runtime_totals(sources):
    totals = {}
    additive = ("contexts", "image_presentations", "input_tokens", "visual_tokens", "gpu_forward_seconds",
                "preprocessing_seconds", "process_wall_seconds", "recorded_failures")
    for name, selected in (("reused", [source for source in sources if source["origin"] == "pilot"]),
                           ("new", [source for source in sources if source["origin"] == "new"]), ("total", sources)):
        values = [source["runtime_totals"] for source in selected]
        totals[name] = {key: math.fsum(value[key] for value in values) if key.endswith("seconds") else sum(value[key] for value in values)
                        for key in additive}
        totals[name].update({key: max(value[key] for value in values) for key in ("peak_memory_allocated_bytes", "peak_memory_reserved_bytes")})
        totals[name]["resumed_sources"] = sum(value["resumed"] for value in values)
    return totals


def compare_numeric_tree(actual, expected, label, tolerance=1e-10):
    if isinstance(expected, dict):
        require(set(actual) == set(expected), f"{label}: dictionary coverage differs")
        for key, value in expected.items():
            compare_numeric_tree(actual[key], value, f"{label}/{key}", tolerance)
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"{label}: list length differs")
        for index, value in enumerate(expected):
            compare_numeric_tree(actual[index], value, f"{label}/{index}", tolerance)
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        require(actual == expected and type(actual) is type(expected), f"{label}: nonnumeric value differs")
    else:
        close(actual, expected, label, tolerance)


def exposure_changes(before, after, positives, negatives):
    positives, negatives = set(positives), set(negatives)
    added, removed = set(after[:10]) - set(before[:10]), set(before[:10]) - set(after[:10])
    return {"known_positives_gained": len(added & positives), "known_positives_lost": len(removed & positives),
            "explicit_negatives_added": len(added & negatives), "explicit_negatives_removed": len(removed & negatives),
            "unjudged_added": len(added - positives - negatives), "unjudged_removed": len(removed - positives - negatives)}


def verify_origin(origin, record, source, cache_sha):
    key = [record[field] for field in ("query_id", "group_id", "order")]
    expected = {"query_id": key[0], "group_id": key[1], "order": key[2], "origin": source["origin"],
                "source_cache": source["cache_path"], "source_cache_sha256": cache_sha,
                "source_key": key, "source_run_fingerprint": source["run_fingerprint"],
                "record_sha256": collector_fingerprint(record),
                "record_hash_serialization": "UTF-8 JSON, sorted keys, compact separators, ensure_ascii=False, allow_nan=False"}
    require(origin == expected, "Origin sidecar rewrites, misattributes or changes an actual source observation")


def verify_sources_and_merge(files, data, directory):
    source_specs = [(ROOT / "results/gca_smoke/setwise_scores.jsonl", data["reused"], True, None)]
    source_specs.extend((Path(shard["cache_path"]), set(shard["query_ids"]), False, shard) for shard in data["manifest"]["shards"])
    sources = [source_run(files, data, directory, cache, qids, is_pilot, shard)
               for cache, qids, is_pilot, shard in source_specs]
    require(len({source["run_fingerprint"] for source in sources}) == 5, "Actual five source runs do not retain distinct provenance")
    merged_rows = files.records(directory / "setwise_scores.jsonl")
    origins = files.records(directory / "origin_sidecar.jsonl")
    key_fields = ("query_id", "group_id", "order")
    merged, sidecar = keyed(merged_rows, key_fields), keyed(origins, key_fields)
    intended_keys = [tuple(context[field] for field in key_fields) for context in data["contexts"]]
    require(len(merged_rows) == len(origins) == 1296 and list(merged) == list(sidecar) == intended_keys,
            "Merged cache/sidecar is incomplete, duplicated or not in the exact canonical order")
    checked, matched = {}, set()
    for source in sources:
        digest = files.hashes[files.resolve(source["cache_path"])]
        for record in source["records"]:
            key = tuple(record[field] for field in key_fields)
            require(key not in matched and merged[key] == record, "Merged observation is rewritten or has multiple source origins")
            verify_origin(sidecar[key], record, source, digest)
            matched.add(key)
        checked.update(source["checked"])
    require(matched == set(intended_keys) and len(checked) == 1296, "Not every actual context has one validated origin")
    counts = Counter(row["origin"] for row in origins)
    require(counts == {"pilot": 72, "new": 1224}, "Actual reused/new observation counts differ")
    require(all((row["origin"] == "pilot") == (row["query_id"] in data["reused"]) for row in origins),
            "A query's observations mix reused and newly collected evidence")
    totals = runtime_totals(sources)
    provenance = files.load(directory / "merge_provenance.json")
    require(provenance["protocol_sha256"] == data["protocol_sha256"] and provenance["record_count"] == 1296
            and provenance["merged_sha256"] == files.hashes[files.resolve(directory / "setwise_scores.jsonl")]
            and provenance["origin_sidecar_sha256"] == files.hashes[files.resolve(directory / "origin_sidecar.jsonl")],
            "Merged-cache provenance hashes/counts differ")
    require(len(provenance["source_runs"]) == 5, "Merge provenance omits source runs")
    for stored, source in zip(provenance["source_runs"], sources):
        for field in ("cache_path", "origin", "run_fingerprint", "configuration", "summary", "processes", "runtime"):
            require(stored[field] == source[field], f"Merge source provenance differs: {field}")
        files.sources(stored["artifacts"])
        compare_numeric_tree(stored["runtime_totals"], source["runtime_totals"], "Per-source actual runtime", 1e-8)
    compare_numeric_tree(provenance["runtime_totals"], totals, "Actual reused/new runtime totals", 1e-8)
    return merged_rows, checked, totals, provenance


def audit(directory, inputs_only=False, contract_only=False):
    directory = directory.resolve()
    files = AuditFiles()
    data = verify_contract(files, directory, require_protocol=not inputs_only)
    if inputs_only or contract_only:
        files.finish()
        return {"status": "INPUT_PASS" if inputs_only else "CONTRACT_PASS", "actual_new_model_outputs_audited": False,
                "query_count": 216, "planned_contexts": 1296, "reused_contexts": 72, "new_contexts": 1224,
                "protocol_sha256": data["protocol_sha256"], "unique_pinned_images": len(data["pins"]),
                "small_checkpoint_files_independently_hashed": data["small_model_files"]}
    records, checked, actual_runtime, merge_provenance = verify_sources_and_merge(files, data, directory)
    analysis = files.load(directory / "analysis_summary.json")
    require(analysis["execution_integrity_passed"] is True and analysis["population_accuracy_success_declared"] is False
            and analysis["untouched_validation"] is False and analysis["main_controller_unchanged"] is True
            and analysis["model_thresholds_or_routes_tuned_on_this_collection"] is False, "Analysis misstates method/development scope")
    counts = {"query_count": 216, "component_count": 36, "family_count": 36,
              "actual_reused_setwise_prompts": 72, "actual_new_setwise_prompts": 1224, "actual_total_setwise_prompts": 1296,
              "actual_reused_image_presentations": 720, "actual_new_image_presentations": 12240, "actual_total_image_presentations": 12960,
              "cached_real_original20_scores_reused": 4320, "logical_ranking_prompts_whole_panel": 5616,
              "logical_image_presentations_whole_panel": 21600}
    require(all(analysis[field] == value for field, value in counts.items()), "Actual/logical collection counts differ")
    require(analysis["protocol_sha256"] == data["protocol_sha256"]
            and analysis["merged_cache_sha256"] == files.hashes[files.watch(directory / "setwise_scores.jsonl")]
            and analysis["origin_sidecar_sha256"] == files.hashes[files.watch(directory / "origin_sidecar.jsonl")]
            and analysis["analysis_script_sha256"] == files.hashes[files.watch(ROOT / "scripts/analyze_gca_development.py")]
            and analysis["analysis_plan_sha256"] == files.hashes[files.watch(directory / "analysis_plan.json")], "Analysis evidence/source hashes differ")
    require(analysis["source_runs"] == merge_provenance["source_runs"], "Analysis source-run provenance changed")
    compare_numeric_tree(analysis["source_runtime_accounting"], actual_runtime, "Reported actual physical source costs", 1e-8)
    for policy in POLICIES:
        expected = data["analysis_plan"]["cost_per_query"][policy]
        require(analysis["logical_per_query_costs"][policy] == {"ranking_prompts": expected["prompts"], "image_presentations": expected["images"]},
                "Hypothetical deployment costs differ, including actual one-order policies")
    actual_tokens = {}
    for name, subset in (("reused", [row for row in records if row["query_id"] in data["reused"]]),
                         ("new", [row for row in records if row["query_id"] not in data["reused"]]), ("total", records)):
        actual_tokens[name] = {"setwise_prompts": len(subset), "image_presentations": len(subset) * 10,
                              "input_tokens": sum(row["result"]["input_tokens"] for row in subset),
                              "visual_tokens": sum(row["result"]["visual_tokens"] for row in subset),
                              "max_input_tokens": max(row["result"]["input_tokens"] for row in subset)}
    require(analysis["actual_support_and_token_accounting"] == actual_tokens, "Per-origin actual token accounting differs")
    outputs = keyed(files.records(directory / "controller_results.jsonl"), ("query_id",))
    require(set(outputs) == {(qid,) for qid in data["plans"]}, "Missing/extra per-query controller output")
    with files.watch(directory / "per_query_policy_metrics.csv").open(newline="") as handle:
        reported_metrics = keyed(list(csv.DictReader(handle)), ("query_id", "policy"))
    require(set(reported_metrics) == {(qid, policy) for qid in data["plans"] for policy in POLICIES}, "Per-query metric matrix is incomplete")
    measurements, reconstructions, admissions, reasons = [], {}, 0, Counter()
    order_agreement, admitted_disagreement = 0, 0
    admissions_by_slot, top10_changes = Counter(), Counter()
    delta_values, isolated_values = [], []
    for qid, plan in data["plans"].items():
        source, info = data["coverage"][qid,], data["metadata"][qid]
        observations = {group["group_id"]: {order: checked[qid, group["group_id"], order] for order in ORDERS} for group in plan["groups"]}
        rankings = pointwise_rankings(plan, data["breadth"][qid,]["candidate_ids"], data["breadth"][qid,]["original_scores"])
        decisions = {}
        for policy in ("gca", "agreement_required", "forward_only", "reverse_only"):
            rankings[policy], decisions[policy] = comparative_ranking(plan, observations, policy)
        actual = outputs[qid,]
        require(actual["policy_rankings"] == rankings and actual["ranking"] == rankings["gca"]
                and actual["baseline_ranking"] == plan["baseline_ranking"] and actual["evidence_complete"] is True,
                "A full policy ranking differs from independent reconstruction")
        changes = {policy: exposure_changes(rankings["original20"], rankings[policy], source["positives"], source["negatives"])
                   for policy in POLICIES}
        require(actual["exposure_changes_vs_original20"] == changes, "Per-policy positives/negatives/unjudged added or lost differ")
        top10_changes.update(changes["gca"])
        require(actual["setwise_contexts_observed"] == actual["setwise_contexts_planned"] == 6
                and actual["ranking_prompts_planned"] == 26 and actual["image_presentations_planned"] == 100,
                "Primary controller context/logical budget differs")
        source_metrics = {}
        for policy in POLICIES:
            calculated = metrics(rankings[policy], source["positives"], source["negatives"])
            stored = reported_metrics[qid, policy]
            for field in ("intent_id", "reference_group", "component_id"):
                require(stored[field] == info[field], "Per-query metric grouping identity differs")
            require(stored["is_reused_pilot"].lower() == str(info["is_reused_pilot"]).lower(), "Sensitivity/reuse metric classification differs")
            for field, value in calculated.items():
                close(float(stored[field]), value, f"Manual per-query {qid}/{policy}/{field}")
            measurements.append({"query_id": qid, **info, "policy": policy, **calculated})
            source_metrics[policy] = calculated
        delta = source_metrics["gca"]["ap10"] - source_metrics["original20"]["ap10"]
        close(actual["gca_minus_original20_ap10"], delta, "Whole-ranking known AP change")
        delta_values.append(delta)
        stored_decisions = {decision["group_id"]: decision for decision in actual["decisions"]}
        require(set(stored_decisions) == {"g0", "g1", "g2"}, "Primary decision group coverage differs")
        local_admissions = 0
        for group, decision in zip(plan["groups"], decisions["gca"]):
            stored = stored_decisions[group["group_id"]]
            winner = decision["winner"]
            require(stored["selected_candidate_id"] == winner and stored["accepted"] is (winner is not None)
                    and stored["reason"] == decision["reason"], "Main admission or valid-abstention reason differs")
            compare_numeric_tree(stored["pooled_choice_scores"], decision["pooled"], "Canonical softmax/mean pooling", 1e-12)
            reasons[decision["reason"]] += 1
            sets = [canonical_argmax(group, order, observations[group["group_id"]][order][0]) for order in ORDERS]
            agree = sets[0] == sets[1]
            order_agreement += agree
            admitted_disagreement += winner is not None and not agree
            if winner is not None:
                local_admissions += 1
                admissions_by_slot[str(group["incumbent_slot"])] += 1
                trial = list(plan["baseline_ranking"])
                i, j = group["incumbent_slot"] - 1, plan["candidate_ids"].index(winner)
                trial[i], trial[j] = trial[j], trial[i]
                isolated_values.append(metrics(trial, source["positives"], source["negatives"])["ap10"] - source_metrics["original20"]["ap10"])
        require(actual["accepted_count"] == local_admissions, "Per-query accepted replacement total differs")
        admissions += local_admissions
        reconstructions[qid] = {"gca_ranking": rankings["gca"], "accepted_count": local_admissions,
                                "policy_ranking_sha256": {policy: controller_fingerprint(ranking) for policy, ranking in rankings.items()}}
    summaries, contrasts, bootstrap_checks = {}, {}, {}
    for cohort, seed in COHORT_SEEDS.items():
        qids = set(data["plans"]) if cohort == "all216" else set(data["plans"]) - data["reused"]
        summaries[cohort], contrasts[cohort], units, draw_hash = cohort_summary(measurements, qids, seed)
        expected_count = 216 if cohort == "all216" else 204
        require(len(qids) == expected_count and len(units) == expected_count // 6, "Incomplete full or sensitivity cohort")
        require(analysis["cohort_counts"][cohort] == {"queries": expected_count, "components": len(units), "families": len(units), "wordings_per_family": 6}, "Reported cohort dependency counts differ")
        compare_numeric_tree(analysis["summaries"][cohort], summaries[cohort], "Manual family-weighted summaries", 1e-12)
        compare_numeric_tree(analysis["contrasts"][cohort], contrasts[cohort], "Independent paired component bootstrap", 1e-12)
        bootstrap = analysis["bootstrap"][cohort]
        require(bootstrap["replicates"] == 10000 and bootstrap["seed"] == seed
                and bootstrap["sorted_component_ids"] == units and bootstrap["draw_indices_sha256"] == draw_hash,
                "Actual paired component bootstrap draw indices differ")
        bootstrap_checks[cohort] = {"components": len(units), "seed": seed, "replicates": 10000, "draw_indices_sha256": draw_hash}
    conditions = progression_conditions(summaries, contrasts)
    require(analysis["progression_gate"]["conditions"] == conditions
            and analysis["progression_gate"]["numeric_tolerance"] == GATE_TOLERANCE
            and analysis["progression_gate"]["all_passed"] is all(conditions.values())
            and analysis["advancement_gate_passed"] is all(conditions.values()), "Conjunctive development-advancement result differs")
    require(analysis["accepted_replacements"] == admissions and analysis["admission_reason_counts"] == dict(reasons)
            and analysis["admissions_by_slot"] == dict(admissions_by_slot), "Aggregate admission diagnostics differ")
    require(analysis["all_unchanged_inputs"] == sum(row["accepted_count"] == 0 for row in reconstructions.values())
            and analysis["gca_top10_changes_vs_original20"] == dict(top10_changes), "Aggregate unchanged/exposure-change diagnostics differ")
    for field, value in {"known_ap_inputs_helped": sum(value > 0 for value in delta_values),
                         "known_ap_inputs_harmed": sum(value < 0 for value in delta_values),
                         "known_ap_inputs_unchanged": sum(value == 0 for value in delta_values),
                         "accepted_isolated_known_ap_helpful": sum(value > 0 for value in isolated_values),
                         "accepted_isolated_known_ap_harmful": sum(value < 0 for value in isolated_values),
                         "accepted_isolated_known_ap_neutral": sum(value == 0 for value in isolated_values),
                         "accepted_despite_order_disagreement": admitted_disagreement}.items():
        require(analysis[field] == value, f"Reported known-label/order diagnostic differs: {field}")
    require(analysis["canonical_argmax_set_agreement"]["consistent"] == order_agreement
            and analysis["canonical_argmax_set_agreement"]["total"] == 648, "Full canonical tied-set order agreement differs")
    masses = [row["result"]["label_mass"] for row in records]
    label_mass = {"minimum": min(masses), "mean": math.fsum(masses) / len(masses), "maximum": max(masses),
                  "format_guard_failures": sum(not row["result"]["format_guard_passed"] for row in records),
                  "outside_global_greedy_tokens": sum(not row["result"]["greedy_is_allowed"] for row in records)}
    compare_numeric_tree(analysis["answer_label_mass"], label_mass, "Actual answer-format diagnostics", 1e-12)
    for path, before in data["model_stats"].items():
        stat = path.stat()
        require((stat.st_size, stat.st_mtime_ns, stat.st_ino) == before, "Checkpoint files changed during the audit")
    files.finish()
    return {"status": "PASS", "audit_version": "gca-full-development-independent-v1",
            "checked_utc": datetime.now(timezone.utc).isoformat(), "auditor_source_sha256": sha(Path(__file__)),
            "protocol_sha256": data["protocol_sha256"],
            "analysis_summary_sha256": files.hashes[files.resolve(directory / "analysis_summary.json")],
            "setwise_cache_sha256": files.hashes[files.resolve(directory / "setwise_scores.jsonl")],
            "origin_sidecar_sha256": files.hashes[files.resolve(directory / "origin_sidecar.jsonl")],
            "merge_provenance_sha256": files.hashes[files.resolve(directory / "merge_provenance.json")],
            "all_controller_rankings_reconstructed_exactly": True, "all_nine_policy_rankings_reconstructed_exactly": True,
            "score_logprob_identity_and_budget_checks_passed": True, "all_reused_pilot_observations_unchanged": True,
            "all_protocol_source_hashes_unchanged": True, "all_1296_origins_verified": True,
            "all_paired_bootstrap_draws_quantiles_and_contrasts_verified": True, "advancement_conditions_verified": True,
            "query_count": 216, "component_count": 36, "context_count": 1296,
            "actual_new_contexts": 1224, "actual_reused_contexts": 72, "accepted_replacements": admissions,
            "advancement_gate_passed": all(conditions.values()), "advancement_conditions": conditions,
            "bootstrap_checks": bootstrap_checks, "actual_token_accounting": actual_tokens,
            "small_checkpoint_files_independently_hashed": data["small_model_files"],
            "large_checkpoint_weights_rehashed_by_this_auditor": False,
            "large_checkpoint_integrity_basis": "Pinned root pre-inference SHA256 record plus actual file size/profile and unchanged stat checks",
            "full_attention_masks_independently_replayed": False,
            "rankings_reconstructed": reconstructions,
            "scope": "Independent standard-library audit with no controller/scorer/shared-I/O/analyzer import or model inference. All216 and204 sensitivity remain development. Nominal bootstrap intervals and point guards are not generalization, noninferiority or safety guarantees."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/gca_development")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--validate-inputs-only", action="store_true")
    stage.add_argument("--validate-contract-only", action="store_true")
    args = parser.parse_args()
    if args.directory.resolve() != (ROOT / "results/gca_development").resolve():
        parser.error("This read-only study auditor may write only results/gca_development/independent_audit.json")
    output = args.directory / "independent_audit.json"
    preflight = args.validate_inputs_only or args.validate_contract_only
    try:
        result = audit(args.directory, args.validate_inputs_only, args.validate_contract_only)
    except (AuditError, KeyError, TypeError, OSError, json.JSONDecodeError) as error:
        if not preflight:
            output.write_text(json.dumps({"status": "FAIL", "error_type": type(error).__name__, "error": str(error)}, indent=2) + "\n")
        print(f"Independent GCA development audit failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    if not preflight:
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rankings_reconstructed"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


