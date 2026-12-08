#!/usr/bin/env python3
"""Corrected post-collection independent GCA audit; preserve original failure.

Only collector provenance fingerprints change to UTF-8 JSON (ensure_ascii=False).
Controller context-ID fingerprints retain the original default-ASCII convention.
The explicit amendment records the correction and unchanged frozen evidence.

Uses the standard library, never imports the controller, scorer or analyzer,
and never loads a neural model. Missing/malformed evidence fails the audit;
validly recorded answer-format failures are reconstructed as retained slots.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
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


def fingerprint(value):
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
    integer(width, "source width", 28); integer(height, "source height", 28)
    require(max(width, height) / min(width, height) <= 200, "Unsupported source aspect ratio")
    factor = 28
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > maximum:
        scale = math.sqrt(height * width / maximum)
        h, w = math.floor(height / scale / factor) * factor, math.floor(width / scale / factor) * factor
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


def audit(directory, score_path, output_path, contract_only=False):
    watched = {}
    def watch(path):
        path = Path(path).resolve()
        require(path.is_file(), f"Required artifact missing: {path}")
        digest = sha(path)
        require(path not in watched or watched[path] == digest, f"Artifact changed during audit: {path}")
        watched[path] = digest
        return path
    def load(path):
        return decode(watch(path).read_text())
    def load_rows(path):
        return list(rows(watch(path)))
    def resolve(path):
        path = Path(path)
        return path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    def check_sources(items):
        seen = set()
        for item in items:
            path = resolve(item["path"])
            require(path not in seen, f"Duplicate source artifact: {path}")
            seen.add(path)
            require(sha(watch(path)) == item["sha256"], f"Changed frozen source: {path}")
        return seen

    directory = directory.resolve()
    manifest_path, inputs_path, protocol_path = (directory / name for name in ("manifest.json", "inputs.jsonl", "protocol.json"))
    manifest, protocol = load(manifest_path), load(protocol_path)
    protocol_hash = watched[protocol_path]
    checksum_path = directory / "protocol.sha256"
    if checksum_path.exists():
        require(watch(checksum_path).read_text().split()[0] == protocol_hash, "Protocol checksum changed")
    bound = check_sources(protocol["source_artifacts"])
    check_sources(manifest["source_artifacts"])
    required = [manifest_path, inputs_path, ROOT / "prompts/gca_setwise_v1.json",
                ROOT / "src/grouped_setwise_admission.py", ROOT / "src/gca_verifier.py",
                ROOT / "scripts/run_gca_setwise_pilot.py", ROOT / "scripts/run_local_verifier.py",
                ROOT / "results/development_full/model_scores.jsonl",
                ROOT / "results/breadth_development/coverage/top100_manifest.jsonl",
                ROOT / "results/full_gallery/full_gallery_manifest.jsonl"]
    require({p.resolve() for p in required} <= bound, "Protocol omits necessary pinned sources")
    require(manifest["split"] == "development" and manifest["selection_seed"] == "aca-smoke-v1",
            "Not the declared development-only hash-selected smoke")
    original = {row["query_id"]: row for row in load_rows(ROOT / "results/development_full/model_scores.jsonl")}
    families = sorted({row["intent_id"] for row in original.values()},
                      key=lambda family: (hashlib.sha256(("aca-smoke-v1:" + family).encode()).hexdigest(), family))[:2]
    selected = {qid for qid, row in original.items() if row["intent_id"] in families}
    require(len(selected) == 12 and set(manifest["query_ids"]) == selected
            and set(manifest["selected_intent_ids"]) == set(families), "Incorrect original two-family/all-wording selection")
    require(all(sum(original[qid]["intent_id"] == f for qid in selected) == 6 for f in families), "Incomplete wording family")
    coverage = {row["query_id"]: row for row in load_rows(ROOT / "results/breadth_development/coverage/top100_manifest.jsonl")
                if row["query_id"] in selected}
    plans = keyed(manifest["queries"], ("query_id",))
    require(set(plans) == {(qid,) for qid in selected}, "Manifest does not contain exactly all12 plans")
    expected, independent, paths = {}, {}, set()
    for qid in sorted(selected):
        source, plan = coverage[qid], plans[qid,]
        ids = source["candidate_ids"][:44]
        require(len(ids) == len(set(ids)) == 44 and ids[:20] == original[qid]["candidate_ids"], "Candidate coverage/anchor identities changed")
        scores = [number(row[0], "Original anchor score") for row in original[qid]["scores"]]
        require(len(scores) == 20 and all(0 <= value <= 1 for value in scores), "Invalid original20 scores")
        baseline = [ids[i] for i in sorted(range(20), key=lambda i: (-scores[i], i))] + ids[20:]
        config = {"order_seed": "gca-order-v1", "min_label_mass": .9, "min_score_margin": 0., "include_third_order": False}
        require(plan["version"] == VERSION and plan["candidate_ids"] == ids and plan["anchor_scores"] == scores
                and plan["baseline_ranking"] == baseline and plan["config"] == config, "Plan differs from independent original-cache reconstruction")
        groups = []
        for index, slot in enumerate(SLOTS):
            gid, challengers = f"g{index}", ids[20 + 8 * index:28 + 8 * index]
            incumbent = baseline[slot - 1]
            pool = [incumbent, *challengers]
            forward = sorted(pool, key=lambda cid: (hashlib.sha256(f"gca-order-v1:{qid}:{gid}:{cid}".encode()).hexdigest(), cid))
            group = {"group_id": gid, "incumbent_slot": slot, "incumbent_id": incumbent,
                     "challenger_ids": challengers, "candidate_ids": pool,
                     "orders": {"forward": forward, "reverse": list(reversed(forward))}}
            groups.append(group)
            for order in ORDERS:
                layout = group["orders"][order]
                context = {"query_id": qid, "group_id": gid, "incumbent_id": incumbent,
                           "incumbent_slot": slot, "challenger_ids": challengers, "order": order,
                           "candidate_order": layout, "candidate_label_map": dict(zip(LABELS[:-1], layout))}
                context["context_id"] = fingerprint({"version": VERSION, **context})
                expected[qid, gid, order] = context
        require(plan["groups"] == groups, "Manifest group definitions/hash permutations changed")
        for field in ("positives", "negatives"):
            if field in plan:
                require(plan[field] == source[field], "Manifest public labels changed")
        independent[qid] = {"ids": ids, "baseline": baseline, "groups": groups, "source": source}
    contexts = load_rows(inputs_path)
    intended = keyed(contexts, ("query_id", "group_id", "order"))
    require(len(expected) == len(contexts) == 72 and set(intended) == set(expected)
            and manifest["expected_judgments"] == 72, "Not exactly all72 intended contexts")
    for key, context in intended.items():
        source = coverage[key[0]]
        require(all(context.get(field) == value for field, value in expected[key].items()), "Input context differs from independently reconstructed layout")
        for field in ("intent_id", "reference_group", "reference_signature", "instruction", "reference_image"):
            require(context[field] == source[field], f"Original input {field} changed")
        image_map = {cid: source["candidate_images"][cid] for cid in context["candidate_order"]}
        require(context["candidate_images"] == image_map, "Input candidate image-ID/path binding changed")
        paths.update([context["reference_image"], *image_map.values()])
    prompt = load(ROOT / "prompts/gca_setwise_v1.json")
    require(tuple(prompt["labels"]) == LABELS and prompt["min_label_mass"] == .9, "Ten-label prompt contract changed")
    if contract_only:
        for path, digest in watched.items():
            require(sha(path) == digest, "Frozen contract changed during audit")
        return {"status": "CONTRACT_PASS", "actual_model_outputs_audited": False,
                "query_count": 12, "expected_contexts": 72, "protocol_sha256": protocol_hash}

    score_path = score_path.resolve()
    provenance = load(Path(str(score_path) + ".provenance.json"))
    cfg, run = provenance["configuration"], provenance["run_fingerprint"]
    require(collector_fingerprint(cfg) == run, "Collector configuration fingerprint changed")
    require(cfg["protocol_sha256"] == protocol_hash and cfg["manifest_sha256"] == sha(manifest_path)
            and cfg["inputs_sha256"] == sha(inputs_path) and cfg["prompt_sha256"] == sha(ROOT / "prompts/gca_setwise_v1.json"), "Collector/protocol/input ancestry differs")
    require(cfg["batch_size"] == 1 and cfg["max_input_tokens"] == 8192
            and cfg["min_pixels"] == 200704 and cfg["max_pixels"] == 401408
            and cfg["images_per_context"] == 10 and cfg["new_pointwise_scoring_used"] is False,
            "Frozen image/context/resource policy changed")
    require(cfg["system_prompt"] == prompt["system_prompt"] and cfg["labels"] == list(LABELS)
            and cfg["min_label_mass"] == .9 and cfg["format_guard_requires_allowed_global_greedy"] is True,
            "Actual collector prompt/format profile differs")
    baseline_cfg = load(ROOT / "results/development_full/shards/shard_0/model_scores.jsonl.provenance.json")["configuration"]
    for field in ("model_id", "model_path", "model_revision", "dtype", "attention_implementation", "min_pixels", "max_pixels", "seed", "model_files", "packages"):
        require(cfg[field] == baseline_cfg[field], f"Model initialization profile changed: {field}")
    for field, path in (("script_sha256", ROOT / "scripts/run_gca_setwise_pilot.py"),
                        ("scorer_sha256", ROOT / "src/gca_verifier.py"), ("frozen_loader_sha256", ROOT / "scripts/run_local_verifier.py")):
        require(cfg[field] == sha(watch(path)), f"Actual collector source changed: {field}")
    model_path = Path(cfg["model_path"])
    vocabulary = load(model_path / "tokenizer.json")["model"]["vocab"]
    token_ids = {label: integer(vocabulary[label], "Pinned tokenizer label ID") for label in LABELS}
    require(len(set(token_ids.values())) == 10, "Pinned tokenizer answer IDs are not distinct")
    gallery_path = watch(ROOT / "results/full_gallery/full_gallery_manifest.jsonl")
    gallery = {str(Path(row["image_path"]).resolve()): row for row in rows(gallery_path)
               if str(Path(row["image_path"]).resolve()) in paths and row.get("decoded")}
    require(set(cfg["images"]) == paths and set(gallery) == paths, "Actual input image-set ancestry differs")
    grids = {}
    for path in sorted(paths):
        p = watch(path)
        record, pinned = cfg["images"][path], gallery[path]
        require(record["sha256"] == pinned["sha256"] == watched[p]
                and record["bytes"] == pinned["bytes"] == p.stat().st_size,
                "Actual image bytes differ from pinned gallery identity")
        require(record["dimensions"] == [pinned["width"], pinned["height"]], "Pinned image dimensions differ")
        grids[path] = smart_grid(pinned["width"], pinned["height"])
    cache_list = load_rows(score_path)
    cache = keyed(cache_list, ("query_id", "group_id", "order"))
    require(len(cache) == 72 and set(cache) == set(intended), "Incomplete, extra or duplicate actual72-context cache")
    journal_path = Path(str(score_path) + ".judgments.jsonl")
    require(watch(journal_path).read_bytes().endswith(b"\n"), "Incomplete actual journal tail")
    journal = keyed(load_rows(journal_path), ("query_id", "group_id", "order"))
    require(journal == cache, "Actual journal and materialized cache disagree")
    checked, format_failures, input_tokens, visual_tokens = {}, 0, 0, 0
    for key, record in cache.items():
        context = intended[key]
        require(record["run_fingerprint"] == run and record["input_fingerprint"] == collector_fingerprint(context)
                and all(record.get(field) == value for field, value in context.items()), "Actual cache input identity/provenance changed")
        ordered_paths = [context["reference_image"], *(context["candidate_images"][cid] for cid in context["candidate_order"])]
        result = record["result"]
        checked[key] = score_check(result, expected[key]["candidate_label_map"], [grids[p] for p in ordered_paths],
                                   token_ids, hashlib.sha256(prompt_text(context, prompt).encode()).hexdigest())
        format_failures += not checked[key][1]
        input_tokens += result["input_tokens"]
        visual_tokens += result["visual_tokens"]
    batches = load_rows(Path(str(score_path) + ".batches.jsonl"))
    require(len(batches) == 72 and all(batch["run_fingerprint"] == run and batch["batch_size"] == 1
                                     and batch["image_slots"] == 10 for batch in batches), "Batch/context/image totals disagree")
    require(sum(batch["input_tokens"] for batch in batches) == input_tokens
            and sum(batch["visual_tokens"] for batch in batches) == visual_tokens, "Batch token totals disagree with real records")
    grid_key = lambda values: tuple(tuple(grid) for grid in values)
    require(Counter((batch["input_tokens"], grid_key(batch["image_grid_thw"])) for batch in batches)
            == Counter((row["result"]["input_tokens"], grid_key(row["result"]["image_grid_thw"])) for row in cache_list),
            "Actual batch grids do not cover the result grids")
    for batch in batches:
        require(number(batch["gpu_forward_seconds"], "GPU time") > 0
                and number(batch["preprocessing_seconds"], "Preprocessing time") >= 0, "Invalid measured batch timing")
    collected = load(Path(str(score_path) + ".summary.json"))
    require(collected["event"] == "complete" and collected["run_fingerprint"] == run
            and collected["successful_contexts"] == collected["expected_contexts"] == 72
            and collected["actual_new_image_slots"] == 720
            and collected["logical_reused_pointwise_judgments"] == 240,
            "Collector completion summary does not cover the full real probe")
    analysis_path = directory / "analysis_summary.json"
    analysis = load(analysis_path)
    require(analysis["execution_integrity_passed"] is True and analysis["population_accuracy_success_declared"] is False,
            "Analysis misstates execution/generalization scope")
    for field, value in {"query_count": 12, "families": 2, "actual_new_setwise_prompts": 72,
                         "actual_new_image_presentations": 720, "cached_real_pointwise_scores_reused": 240,
                         "logical_ranking_prompts_whole_panel": 312, "logical_image_presentations_whole_panel": 1200}.items():
        require(analysis[field] == value, f"Analysis budget/count mismatch: {field}")
    runtime = analysis["actual_setwise_runtime"]
    require(runtime["recorded_input_tokens"] == input_tokens
            and runtime["recorded_visual_tokens"] == visual_tokens
            and runtime["max_input_tokens"] == max(row["result"]["input_tokens"] for row in cache_list)
            and runtime["peak_memory_allocated_bytes"] == max(batch["peak_memory_allocated_bytes"] for batch in batches),
            "Analysis token/memory totals disagree with actual context/batch records")
    close(runtime["gpu_forward_seconds"], math.fsum(batch["gpu_forward_seconds"] for batch in batches), "Actual GPU-forward total", 1e-8)
    close(runtime["preprocessing_seconds"], math.fsum(batch["preprocessing_seconds"] for batch in batches), "Actual preprocessing total", 1e-8)
    close(runtime["final_process_wall_seconds"], collected["wall_seconds"], "Final-process wall interval", 1e-8)
    breadth = {row["query_id"]: row for row in load_rows(ROOT / "results/breadth_development/rankings.jsonl") if row["query_id"] in selected}
    outputs = keyed(load_rows(directory / "controller_results.jsonl"), ("query_id",))
    require(set(outputs) == {(qid,) for qid in selected}, "Not all12 controller output rankings")
    csv_path = watch(directory / "per_query_policy_metrics.csv")
    with csv_path.open(newline="") as handle:
        metric_rows = keyed(list(csv.DictReader(handle)), ("query_id", "policy"))
    policies = ("gca", "original20", "original44", "original50", "same_slot_pointwise44")
    require(set(metric_rows) == {(qid, policy) for qid in selected for policy in policies}, "Per-query metric coverage differs")
    measurements, reasons, reconstructed, admissions = [], Counter(), {}, 0
    for qid in sorted(selected):
        data = independent[qid]
        ranking, decisions = list(data["baseline"]), []
        for group in data["groups"]:
            observations = {order: checked[qid, group["group_id"], order] for order in ORDERS}
            winner, reason, pooled = pool_group(group, observations)
            reasons[reason] += 1
            if winner is not None:
                i, j = group["incumbent_slot"] - 1, data["ids"].index(winner)
                require(ranking[i] == group["incumbent_id"] and ranking[j] == winner, "Exact compared-incumbent swap identity failed")
                ranking[i], ranking[j] = ranking[j], ranking[i]
                admissions += 1
            decisions.append({"group_id": group["group_id"], "winner": winner, "reason": reason, "pooled": pooled})
        require(len(ranking) == len(set(ranking)) == 44 and set(ranking) == set(data["ids"]), "Reconstructed ranking is not the full permutation")
        out = outputs[qid,]
        require(out["ranking"] == ranking and out["baseline_ranking"] == data["baseline"]
                and out["evidence_complete"] is True and out["accepted_count"] == sum(d["winner"] is not None for d in decisions),
                "Main controller ranking/admission count differs from independent reconstruction")
        for field, value in {"pointwise_judgments": 20, "setwise_contexts_planned": 6, "setwise_contexts_observed": 6,
                             "ranking_prompts_planned": 26, "image_presentations_planned": 100, "distinct_candidate_images_seen": 44}.items():
            require(out[field] == value, f"Controller resource field differs: {field}")
        actual_decisions = {row["group_id"]: row for row in out["decisions"]}
        require(set(actual_decisions) == {"g0", "g1", "g2"}, "Controller decision group coverage differs")
        for decision in decisions:
            actual = actual_decisions[decision["group_id"]]
            require(actual["reason"] == decision["reason"] and actual["selected_candidate_id"] == decision["winner"]
                    and actual["accepted"] is (decision["winner"] is not None), "Admission/fallback reason differs")
            require(set(actual["pooled_choice_scores"]) == set(decision["pooled"]), "Pooled candidate identity coverage differs")
            for cid, value in decision["pooled"].items():
                close(actual["pooled_choice_scores"][cid], value, "Independent canonical pooling", 1e-12)
        pointwise = breadth[qid]
        full_ids, scores = pointwise["candidate_ids"], pointwise["original_scores"]
        require(full_ids[:44] == data["ids"] and scores[:20] == [x[0] for x in original[qid]["scores"]], "Cached control/anchor source mismatch")
        fixed_pointwise = list(data["baseline"])
        for group in data["groups"]:
            candidates = [group["incumbent_id"], *group["challenger_ids"]]
            winner = max(candidates, key=lambda cid: (scores[full_ids.index(cid)], cid == group["incumbent_id"], -full_ids.index(cid)))
            if winner != group["incumbent_id"]:
                i, j = group["incumbent_slot"] - 1, data["ids"].index(winner)
                fixed_pointwise[i], fixed_pointwise[j] = fixed_pointwise[j], fixed_pointwise[i]
        rankings = {"gca": ranking, "original20": data["baseline"], "same_slot_pointwise44": fixed_pointwise}
        for k in (44, 50):
            rankings[f"original{k}"] = [full_ids[i] for i in sorted(range(k), key=lambda i: (-scores[i], i))]
        for policy in policies:
            calculated = metrics(rankings[policy], data["source"]["positives"], data["source"]["negatives"])
            stored = metric_rows[qid, policy]
            require(stored["intent_id"] == data["source"]["intent_id"] and stored["reference_group"] == data["source"]["reference_group"], "Metric grouping identity changed")
            for field, value in calculated.items():
                close(float(stored[field]), value, f"Manual per-query {policy}/{field}")
            measurements.append({"query_id": qid, "intent_id": data["source"]["intent_id"], "policy": policy, **calculated})
        reconstructed[qid] = {"baseline_ranking": data["baseline"], "ranking": ranking, "decisions": decisions}
    for policy in policies:
        selected_rows = [row for row in measurements if row["policy"] == policy]
        for field in ("ap10", "explicit_negative_rate10", "unjudged_rate10"):
            key = "mean_ap10" if field == "ap10" else field
            close(analysis["summaries"][policy][key], math.fsum(row[field] for row in selected_rows) / 12,
                  f"Manual aggregate {policy}/{key}")
        worst = math.fsum(min(row["ap10"] for row in selected_rows if row["intent_id"] == family) for family in families) / 2
        close(analysis["summaries"][policy]["worst_wording_ap10"], worst, f"Manual worst wording {policy}")
    require(analysis["accepted_replacements"] == admissions and analysis["admission_reason_counts"] == dict(reasons),
            "Analysis admission totals/reasons disagree")
    failures_path = Path(str(score_path) + ".failures.jsonl")
    failures = load_rows(failures_path) if failures_path.exists() else []
    for path, digest in watched.items():
        require(sha(path) == digest, f"Artifact changed during independent audit: {path}")
    return {"status": "PASS", "audit_version": "gca-independent-corrected-v2", "checked_utc": datetime.now(timezone.utc).isoformat(),
            "auditor_source_sha256": sha(Path(__file__)), "protocol_sha256": protocol_hash,
            "analysis_summary_sha256": watched[analysis_path], "setwise_cache_sha256": watched[score_path],
            "comparative_cache_sha256": watched[score_path], "all_controller_rankings_reconstructed_exactly": True,
            "score_logprob_identity_and_budget_checks_passed": True, "query_count": 12, "families": 2,
            "actual_contexts_checked": 72, "actual_image_presentations_checked": 720,
            "input_tokens_checked": input_tokens, "visual_tokens_checked": visual_tokens,
            "valid_answer_format_failures": format_failures, "malformed_evidence_accepted": 0,
            "accepted_replacements_reconstructed": admissions, "admission_reason_counts": dict(reasons),
            "failed_collection_attempts_recorded": len(failures),
            "all_protocol_source_hashes_unchanged": True, "all_input_image_bytes_match_pinned_gallery": True,
            "all_ten_image_grids_independently_reconstructed": True, "rendered_prompt_hashes_reconstructed": True,
            "answer_ids_match_pinned_tokenizer_vocabulary": True, "full_attention_masks_independently_replayed": False,
            "manual_AP_and_exposure_metrics_match_all_policies": True,
            "full_rankings_reconstructed": reconstructed,
            "scope": "Read-only reconstruction from frozen sources and actual cache. No controller/scorer/analyzer import, GPU/model inference, semantic correctness certification or generalization claim. Token budgets use actual stored counts cross-checked against grids and batch totals; attention masks were not replayed."}


def correction_metadata(directory, result):
    amendment_path = directory.resolve() / "audit_utf8_amendment.json"
    amendment = decode(amendment_path.read_text())
    require(amendment["frozen_protocol_sha256"] == result["protocol_sha256"], "Correction amendment identifies another frozen protocol")
    for field in ("original_auditor", "corrected_auditor", "original_failed_audit"):
        item = amendment[field]
        path = Path(item["path"])
        path = path if path.is_absolute() else ROOT / path
        require(sha(path) == item["sha256"], f"Amendment artifact changed: {field}")
        if field == "corrected_auditor":
            require(path.resolve() == Path(__file__).resolve(), "Amendment identifies another corrected source")
        if field == "original_failed_audit":
            require(decode(path.read_text())["status"] == "FAIL", "Original audit failure was not preserved")
    for item in amendment["unchanged_artifacts"]:
        path = Path(item["path"])
        path = path if path.is_absolute() else ROOT / path
        require(item["sha256_before"] == item["sha256_after"] == sha(path), "Amendment's frozen evidence changed")
    require(amendment["gpu_rerun_performed"] is False and amendment["method_or_evidence_changed"] is False,
            "This correction must not alter the method or actual evidence")
    return {"validator_correction_amendment_path": str(amendment_path.relative_to(ROOT)),
            "validator_correction_amendment_sha256": sha(amendment_path),
            "original_failed_audit_preserved": True,
            "validator_correction_scope": "Post-collection auditor-only UTF-8 collector fingerprint correction; controller-ID hashing and all frozen method/data artifacts unchanged"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/gca_smoke")
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-contract-only", action="store_true")
    args = parser.parse_args()
    scores = args.scores or args.directory / "setwise_scores.jsonl"
    output = args.output or args.directory / "independent_audit.json"
    if output.name != "independent_audit.json" or output.resolve().parent != args.directory.resolve():
        parser.error("The read-only auditor may write only DIRECTORY/independent_audit.json")
    try:
        result = audit(args.directory, scores, output, args.validate_contract_only)
        if not args.validate_contract_only:
            result.update(correction_metadata(args.directory, result))
    except (AuditError, KeyError, TypeError, OSError, json.JSONDecodeError) as error:
        if not args.validate_contract_only:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({"status": "FAIL", "error_type": type(error).__name__, "error": str(error)}, indent=2) + "\n")
        print(f"Independent GCA audit failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    if not args.validate_contract_only:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "full_rankings_reconstructed"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
