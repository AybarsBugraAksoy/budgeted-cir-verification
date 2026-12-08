#!/usr/bin/env python3
"""Generate input-only rewrites or score local images with frozen Qwen2.5-VL.

Heavy dependencies load only when a GPU run is explicitly started. Run rewrite
generation first, inspect its saved texts, then score the prepared JSONL.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from budgeted_cir import CachedQuery, normalized_binary_score, validate_cache

SYSTEM_PROMPT = (
    "Judge whether a candidate image satisfies an image modification request. "
    "Compare the reference image with the candidate. Require the requested "
    "change and preserve attributes the request implies should stay the same. "
    "Answer with exactly one token: True or False."
)
REWRITE_SYSTEM = (
    "Rewrite image-modification instructions without changing their meaning. "
    "Preserve every object, requested change, color, material, quantity, negation, "
    "comparison, and requirement to keep an attribute unchanged. Do not add "
    "details, infer image contents, or remove constraints. Return exactly a JSON "
    "object with one key, rewrites, containing two different rewritten strings. "
    "Do not explain your answer."
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(value) -> str:
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode())


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))
    temporary.replace(path)


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def local_image(source: str, base: Path) -> Path:
    if not isinstance(source, str) or not source or "://" in source or source.startswith("data:"):
        raise ValueError("Direct inference requires staged local image paths")
    path = (base / source).resolve()
    if not path.is_file():
        raise ValueError(f"Missing staged image: {path}")
    return path


def parse_rewrites(raw: str, original: str) -> list[str]:
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text[:-3], count=1).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict) or set(parsed) != {"rewrites"}:
        raise ValueError("Rewrite answer must be a JSON object containing only rewrites")
    rewrites = parsed["rewrites"]
    if not isinstance(rewrites, list) or len(rewrites) != 2 or any(
            not isinstance(x, str) or not x.strip() for x in rewrites):
        raise ValueError("Rewrite answer must contain exactly two nonempty strings")
    rewrites = [x.strip() for x in rewrites]
    if len({original.strip(), *rewrites}) != 3:
        raise ValueError("Rewrites must differ from each other and from the original")
    return rewrites


def read_rewrite_system(path: Path | None) -> str:
    prompt = REWRITE_SYSTEM if path is None else path.read_text()
    if not prompt.strip():
        raise ValueError("Rewrite system prompt must be nonempty")
    return prompt


def source_anchor_constraints(instruction: str) -> dict:
    has = lambda word: bool(re.search(r"\b" + re.escape(word) + r"\b", instruction, re.I))
    ambiguous = [word for word in ("design", "style") if has(word)]
    allowed_quantifiers = {word for word in ("all", "every", "each", "entire") if has(word)}
    if re.search(r"\ball\s+over\b", instruction, re.I):
        allowed_quantifiers.add("entire")
    return {"required_exact_tokens": [word for word in ("this", "these", "same") if has(word)] + ambiguous,
            "require_image_reference_binding": any(has(word) for word in ("image", "photo", "picture", "pictured", "depicted", "shown")),
            "forbidden_new_quantifiers": [word for word in ("all", "every", "each", "entire") if word not in allowed_quantifiers],
            "forbid_new_pattern": bool(ambiguous) and not has("pattern")}


def anchor_violations(rewrites: list[str], constraints: dict) -> list[str]:
    violations = []
    for index, rewrite in enumerate(rewrites, 1):
        has = lambda word: bool(re.search(r"\b" + re.escape(word) + r"\b", rewrite, re.I))
        for token in constraints["required_exact_tokens"]:
            if not has(token):
                violations.append(f"rewrite_{index}:missing_exact_token:{token}")
        if constraints["require_image_reference_binding"] and not any(
                has(word) for word in ("image", "photo", "picture", "pictured", "depicted", "shown", "reference")):
            violations.append(f"rewrite_{index}:missing_image_reference_binding")
        for token in constraints["forbidden_new_quantifiers"]:
            if has(token):
                violations.append(f"rewrite_{index}:introduced_quantifier:{token}")
        if constraints["forbid_new_pattern"] and has("pattern"):
            violations.append(f"rewrite_{index}:introduced_pattern_interpretation")
    return violations


def rewrite_messages(instruction: str, system_prompt: str,
                     constraints: dict | None = None,
                     previous_violations: list[str] | None = None) -> list[dict]:
    user = "Original instruction: " + instruction
    if constraints is not None:
        user += ("\nConstraints derived ONLY from this original instruction. Both rewrites must satisfy every constraint. "
                 "Keep each required_exact_tokens word verbatim (case does not matter). "
                 "If require_image_reference_binding is true, retain an explicit image/photo/picture/reference binding. "
                 "Do not use any forbidden_new_quantifiers. If forbid_new_pattern is true, do not introduce pattern.\n" +
                 json.dumps(constraints, sort_keys=True))
    if previous_violations:
        user += "\nPrevious attempt violated these constraint names. Correct them: " + json.dumps(previous_violations)
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": user}]


def answer_token_ids(tokenizer, prefix: str) -> dict[str, int]:
    """Check exact single tokens at this actual assistant-answer boundary."""
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    result = {}
    for label in ("True", "False"):
        standalone = tokenizer.encode(label, add_special_tokens=False)
        complete = tokenizer.encode(prefix + label, add_special_tokens=False)
        if len(standalone) != 1 or complete != prefix_ids + standalone:
            raise ValueError(f"{label} is not an exact single token at the answer boundary")
        if tokenizer.decode(standalone, skip_special_tokens=False) != label:
            raise ValueError("Label token does not decode to the exact label")
        result[label] = standalone[0]
    if result["True"] == result["False"]:
        raise ValueError("True and False share a token ID")
    return result


def read_inputs(path: Path, require_rewrites: bool) -> list[dict]:
    records = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        query = CachedQuery.from_mapping(dict(item, scores=[[0., 0., 0.]] * 20))
        instruction = item.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"Missing original instruction at line {line_number}")
        reference = local_image(item.get("reference_image"), path.parent)
        images = item.get("candidate_images")
        if not isinstance(images, dict) or set(images) != set(query.candidate_ids):
            raise ValueError("candidate_images must match all twenty candidate IDs")
        candidates = {key: local_image(images[key], path.parent) for key in query.candidate_ids}
        item["reference_image"] = str(reference)
        item["candidate_images"] = {key: str(value) for key, value in candidates.items()}
        if require_rewrites:
            rewrites = parse_rewrites(json.dumps({"rewrites": item.get("rewrites")}), instruction)
            provenance = item.get("rewrite_provenance", {})
            if (provenance.get("source_query_id") != query.query_id
                    or provenance.get("source_instruction_sha256") != digest(instruction.encode())
                    or provenance.get("benchmark_paraphrases_used") is not False
                    or not provenance.get("generator_id")):
                raise ValueError("Input-only rewrite provenance is missing or inconsistent")
            item["rewrites"] = rewrites
        records.append({"item": item, "query": query, "reference": reference, "candidates": candidates})
    validate_cache([record["query"] for record in records])
    return records


def image_manifest(records: list[dict]) -> dict:
    paths = {str(record["reference"]) for record in records}
    paths.update(str(path) for record in records for path in record["candidates"].values())
    result = {}
    for source in sorted(paths):
        data = Path(source).read_bytes()
        with Image.open(source) as image:
            size = list(image.size)
            image.verify()
        result[source] = {"sha256": digest(data), "bytes": len(data), "dimensions": size}
    return result


class LocalQwen:
    def __init__(self, args):
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required; launch this driver in the allocated GPU job")
        self.torch = torch
        self.device = "cuda:0"
        self.rewrite_system = args.rewrite_system
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.processor = AutoProcessor.from_pretrained(
            args.model_path, local_files_only=True, min_pixels=args.min_pixels,
            max_pixels=args.max_pixels, use_fast=False)
        self.processor.tokenizer.padding_side = "left"
        started = time.monotonic()
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_path, local_files_only=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map={"": self.device},
            low_cpu_mem_usage=True).eval()
        torch.cuda.synchronize()
        self.load_seconds = time.monotonic() - started
        torch.cuda.reset_peak_memory_stats()
        self.image_cache = {}
        self.min_pixels = args.min_pixels
        self.max_pixels = args.max_pixels
        self.runtime = {"torch": torch.__version__, "transformers": transformers.__version__,
                        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                        "gpu_name": torch.cuda.get_device_name(),
                        "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                        "model_load_seconds": self.load_seconds}

    def _image(self, path: Path):
        key = str(path)
        if key not in self.image_cache:
            with Image.open(path) as image:
                self.image_cache[key] = image.convert("RGB")
        return self.image_cache[key]

    def generate_rewrites(self, instruction: str, max_new_tokens: int,
                          constraints: dict | None = None,
                          previous_violations: list[str] | None = None) -> tuple[str, dict]:
        messages = rewrite_messages(instruction, self.rewrite_system, constraints, previous_violations)
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.device)
        self.torch.cuda.synchronize()
        started = time.monotonic()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False,
                                         max_new_tokens=max_new_tokens, use_cache=True)
        self.torch.cuda.synchronize()
        tokens = output[0, inputs["input_ids"].shape[1]:]
        raw = self.processor.tokenizer.decode(tokens, skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)
        return raw, {"elapsed_seconds": time.monotonic()-started,
                     "input_tokens": inputs["input_ids"].shape[1],
                     "generated_tokens": tokens.shape[0],
                     "max_new_tokens": max_new_tokens, "do_sample": False,
                     "peak_memory_allocated_bytes": self.torch.cuda.max_memory_allocated()}

    def score_batch(self, judgments: list[dict]) -> tuple[list[dict], dict]:
        started = time.monotonic()
        texts, images, label_ids = [], [], []
        for judgment in judgments:
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": [
                            {"type": "text", "text": "Reference image:"}, {"type": "image"},
                            {"type": "text", "text": "Candidate image:"}, {"type": "image"},
                            {"type": "text", "text": "Modification instruction: " + judgment["instruction"] +
                             "\nDoes the candidate satisfy the request? Answer True or False."}]}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            label_ids.append(answer_token_ids(self.processor.tokenizer, text))
            texts.append(text)
            images.extend([self._image(judgment["reference"]), self._image(judgment["candidate"])])
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True,
                                min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        if not bool(inputs["attention_mask"][:, -1].all()):
            raise ValueError("Last batch position must be the real answer prefix; left padding required")
        for i, text in enumerate(texts):
            expected = self.processor.tokenizer.encode(text, add_special_tokens=False)[-8:]
            if inputs["input_ids"][i, -len(expected):].tolist() != expected:
                raise ValueError("Processed multimodal prompt changed the assistant answer suffix")
        input_tokens = inputs["attention_mask"].sum(dim=1).tolist()
        grids = inputs["image_grid_thw"].tolist()
        inputs = inputs.to(self.device)
        self.torch.cuda.synchronize()
        preprocessing_seconds = time.monotonic()-started
        forward_started = time.monotonic()
        with self.torch.inference_mode():
            output = self.model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1)
        self.torch.cuda.synchronize()
        forward_seconds = time.monotonic()-forward_started
        logits = output.logits[:, -1, :].float()
        if not bool(self.torch.isfinite(logits).all()):
            raise ValueError("Model returned nonfinite answer logits")
        logprobs = logits.log_softmax(dim=-1)
        results = []
        for i, ids in enumerate(label_ids):
            true_logit = logits[i, ids["True"]].item()
            false_logit = logits[i, ids["False"]].item()
            results.append({"score": normalized_binary_score(true_logit, false_logit),
                            "true_logit": true_logit, "false_logit": false_logit,
                            "true_logprob": logprobs[i, ids["True"]].item(),
                            "false_logprob": logprobs[i, ids["False"]].item(),
                            "label_token_ids": ids, "input_tokens": input_tokens[i],
                            "image_grid_thw": grids[i*2:i*2+2],
                            "scoring_position": "first answer token after generation prefix",
                            "top_logprobs_truncation": False})
        stats = {"batch_size": len(judgments), "preprocessing_seconds": preprocessing_seconds,
                 "gpu_forward_seconds": forward_seconds,
                 "judgments_per_gpu_second": len(judgments)/forward_seconds,
                 "peak_memory_allocated_bytes": self.torch.cuda.max_memory_allocated(),
                 "peak_memory_reserved_bytes": self.torch.cuda.max_memory_reserved()}
        del output, logits, logprobs, inputs
        return results, stats


def load_journal(path: Path, run_fingerprint: str, rewrite: bool) -> dict:
    result = {}
    if not path.exists():
        return result
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        row = json.loads(line)
        if row.get("run_fingerprint") != run_fingerprint:
            raise ValueError("Journal provenance conflicts with this run")
        key = row["query_id"] if rewrite else (row["query_id"], row["candidate_id"], row["view_index"])
        if key in result:
            raise ValueError(f"Duplicate journal key at line {line_number}")
        if not rewrite:
            scored = row["result"]
            expected = normalized_binary_score(scored["true_logit"], scored["false_logit"])
            score = scored["score"]
            if not math.isfinite(score) or not math.isclose(score, expected, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Saved score conflicts with its label logits")
        result[key] = row
    return result


def score_cache(records: list[dict], rows: dict, output: Path, run_fingerprint: str) -> int:
    complete = []
    for record in records:
        query = record["query"]
        if any((query.query_id, candidate, view) not in rows for candidate in query.candidate_ids for view in range(3)):
            continue
        item = {key: record["item"][key] for key in
                ("query_id", "intent_id", "reference_group", "candidate_ids", "positives", "negatives")}
        item["scores"] = [[rows[(query.query_id, candidate, view)]["result"]["score"]
                           for view in range(3)] for candidate in query.candidate_ids]
        item["run_fingerprint"] = run_fingerprint
        CachedQuery.from_mapping(item)
        complete.append(item)
    atomic_jsonl(output, complete)
    return len(complete)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--revision", required=True, help="Pinned full Hugging Face commit SHA")
    parser.add_argument("--generate-rewrites", action="store_true")
    parser.add_argument("--rewrite-system-file", type=Path,
                        help="Optional exact system prompt for input-only rewrite generation")
    parser.add_argument("--enforce-anchor-gate", action="store_true",
                        help="Enforce source-only lexical/reference constraints with at most two attempts")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--min-pixels", type=int, default=256*28*28)
    parser.add_argument("--max-pixels", type=int, default=512*28*28)
    parser.add_argument("--seed", type=int, default=586)
    args = parser.parse_args()
    args.rewrite_system = read_rewrite_system(args.rewrite_system_file)
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be the full forty-character lowercase commit SHA")
    if args.batch_size < 1 or args.max_new_tokens < 1 or not 0 < args.min_pixels <= args.max_pixels:
        parser.error("Batch size, generation limit, and pixel bounds must be positive")
    if not args.model_path.is_dir():
        parser.error("Pinned model must already be downloaded to --model-path")
    records = read_inputs(args.inputs.resolve(), not args.generate_rewrites)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    images = image_manifest(records)
    configuration = {"input_sha256": digest(args.inputs.read_bytes()),
                     "script_sha256": digest(Path(__file__).read_bytes()),
                     "model_id": args.model_id, "model_path": str(args.model_path.resolve()),
                     "model_revision": args.revision,
                     "revision_verification": "snapshot_directory" if args.model_path.resolve().name == args.revision else "declared_revision_with_local_artifacts",
                     "mode": "generate_rewrites" if args.generate_rewrites else "score",
                     "system_prompt": args.rewrite_system if args.generate_rewrites else SYSTEM_PROMPT,
                     "rewrite_system_file": str(args.rewrite_system_file.resolve()) if args.rewrite_system_file else None,
                     "rewrite_system_sha256": digest(args.rewrite_system.encode()),
                     "enforce_anchor_gate": args.enforce_anchor_gate,
                     "max_rewrite_attempts": 2 if args.enforce_anchor_gate else 1,
                     "anchor_gate_note": "Lexical/reference checks do not prove semantic equivalence",
                     "dtype": "bfloat16", "attention_implementation": "sdpa",
                     "min_pixels": args.min_pixels, "max_pixels": args.max_pixels,
                     "batch_size": args.batch_size, "seed": args.seed,
                     "max_new_tokens": args.max_new_tokens if args.generate_rewrites else 0,
                     "model_files": {p.name: {"bytes": p.stat().st_size}
                                     for p in args.model_path.iterdir() if p.is_file()},
                     "images": images,
                     "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "Pillow")}}
    run_fingerprint = fingerprint(configuration)
    provenance_path = args.output.with_suffix(args.output.suffix + ".provenance.json")
    journal_path = args.output.with_suffix(args.output.suffix + ".judgments.jsonl")
    stats_path = args.output.with_suffix(args.output.suffix + ".batches.jsonl")
    failure_path = args.output.with_suffix(args.output.suffix + ".failures.jsonl")
    attempts_path = args.output.with_suffix(args.output.suffix + ".attempts.jsonl")
    summary_path = args.output.with_suffix(args.output.suffix + ".summary.json")
    if provenance_path.exists():
        if json.loads(provenance_path.read_text()).get("run_fingerprint") != run_fingerprint:
            raise ValueError("Existing output provenance differs; use a distinct output path")
    elif args.output.exists() or journal_path.exists():
        raise ValueError("Existing output lacks provenance; refusing unsafe resume")
    provenance = {"run_fingerprint": run_fingerprint, "configuration": configuration,
                  "hostname": os.uname().nodename, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    rows = load_journal(journal_path, run_fingerprint, args.generate_rewrites)
    started = time.monotonic()
    model = LocalQwen(args)
    provenance["runtime"] = model.runtime
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"event": "model_loaded", **model.runtime}), flush=True)
    if args.generate_rewrites:
        outputs = []
        for record in records:
            item = dict(record["item"])
            query_id = record["query"].query_id
            if query_id not in rows:
                constraints = source_anchor_constraints(item["instruction"]) if args.enforce_anchor_gate else None
                violations, attempts = [], []
                for attempt_number in range(1, (2 if args.enforce_anchor_gate else 1) + 1):
                    raw, stats, parse_error = None, None, None
                    try:
                        raw, stats = model.generate_rewrites(item["instruction"], args.max_new_tokens,
                                                            constraints, violations)
                        try:
                            rewrites = parse_rewrites(raw, item["instruction"])
                            violations = anchor_violations(rewrites, constraints) if constraints is not None else []
                        except ValueError as exc:
                            violations = ["invalid_json_or_distinctness"]
                            parse_error = str(exc)
                    except Exception as exc:
                        append_jsonl(failure_path, {"run_fingerprint": run_fingerprint, "query_id": query_id,
                                                   "attempt": attempt_number, "error_type": type(exc).__name__,
                                                   "error": str(exc), "raw_response": raw})
                        raise
                    attempt = {"run_fingerprint": run_fingerprint, "query_id": query_id,
                               "attempt": attempt_number, "raw_response": raw, "stats": stats,
                               "constraints": constraints, "violations": violations, "parse_error": parse_error}
                    append_jsonl(attempts_path, attempt)
                    attempts.append(attempt)
                    if not violations:
                        break
                if violations:
                    append_jsonl(failure_path, {"run_fingerprint": run_fingerprint, "query_id": query_id,
                                               "error_type": "RewriteGateFailure", "violations": violations,
                                               "attempts": attempts})
                    raise ValueError(f"Rewrite validation failed after {len(attempts)} attempts for {query_id}: {violations}")
                row = {"run_fingerprint": run_fingerprint, "query_id": query_id,
                       "raw_response": raw, "rewrites": rewrites, "stats": stats,
                       "constraints": constraints, "attempts": attempts}
                append_jsonl(journal_path, row)
                rows[query_id] = row
            item["rewrites"] = rows[query_id]["rewrites"]
            item["rewrite_provenance"] = {"source_query_id": query_id,
                "source_instruction_sha256": digest(item["instruction"].encode()),
                "generator_id": args.model_id, "generator_revision": args.revision,
                "generator_run_fingerprint": run_fingerprint,
                "prompt_sha256": digest(args.rewrite_system.encode()), "benchmark_paraphrases_used": False,
                "image_input_used": False, "semantic_review": "pending",
                "anchor_gate_passed": args.enforce_anchor_gate,
                "anchor_gate_note": "Passing lexical/reference constraints does not establish semantic equivalence",
                "raw_response_sha256": digest(rows[query_id]["raw_response"].encode())}
            outputs.append(item)
            atomic_jsonl(args.output, outputs)
            print(json.dumps({"event": "rewrites_complete", "query_id": query_id,
                              "rewrites": item["rewrites"]}, ensure_ascii=False), flush=True)
        summary = {"mode": "generate_rewrites", "complete_inputs": len(outputs),
                   "rewrite_count": 2*len(outputs), "wall_seconds": time.monotonic()-started}
    else:
        pending = []
        for record in records:
            item, query = record["item"], record["query"]
            for candidate in query.candidate_ids:
                for view, instruction in enumerate([item["instruction"], *item["rewrites"]]):
                    if (query.query_id, candidate, view) not in rows:
                        pending.append({"query_id": query.query_id, "candidate_id": candidate,
                                        "view_index": view, "instruction": instruction,
                                        "reference": record["reference"], "candidate": record["candidates"][candidate]})
        for offset in range(0, len(pending), args.batch_size):
            batch = pending[offset:offset+args.batch_size]
            try:
                results, stats = model.score_batch(batch)
            except Exception as exc:
                append_jsonl(failure_path, {"run_fingerprint": run_fingerprint,
                                           "batch_keys": [[x["query_id"], x["candidate_id"], x["view_index"]] for x in batch],
                                           "error_type": type(exc).__name__, "error": str(exc)})
                raise
            for judgment, result in zip(batch, results):
                row = {"run_fingerprint": run_fingerprint,
                       **{key: judgment[key] for key in ("query_id", "candidate_id", "view_index")}, "result": result}
                append_jsonl(journal_path, row)
                rows[(row["query_id"], row["candidate_id"], row["view_index"])] = row
            append_jsonl(stats_path, {"run_fingerprint": run_fingerprint, "batch_offset": offset, **stats})
            complete = score_cache(records, rows, args.output, run_fingerprint)
            progress = {"event": "score_batch_complete", "successful_judgments": len(rows),
                        "expected_judgments": len(records)*60, "complete_inputs": complete,
                        "last_batch": stats, "elapsed_seconds": time.monotonic()-started}
            summary_path.write_text(json.dumps(progress, indent=2) + "\n")
            print(json.dumps(progress), flush=True)
        complete = score_cache(records, rows, args.output, run_fingerprint)
        summary = {"mode": "score", "successful_judgments": len(rows),
                   "expected_judgments": len(records)*60, "new_judgments": len(pending),
                   "complete_inputs": complete, "wall_seconds": time.monotonic()-started}
    summary.update(run_fingerprint=run_fingerprint, model_runtime=model.runtime,
                   output=str(args.output), semantic_equivalence="requires_audit")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"event": "complete", **summary}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
