#!/usr/bin/env python3
"""Collect strict three-wording verifier scores from a user-started VLM API.

No HTTP occurs on import. Running the CLI contacts the specified endpoint;
the default endpoint is local. This script does not start a model or acquire
compute. Both answer labels must be returned at the same first token position.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from budgeted_cir import CachedQuery, normalized_binary_score, validate_cache


SYSTEM_PROMPT = (
    "Judge whether a candidate image satisfies an image modification request. "
    "Compare the reference image with the candidate. Require the requested "
    "change and preserve attributes the request implies should stay the same. "
    "Answer with exactly one token: True or False."
)
GENERATION = {"temperature": 0, "max_tokens": 1, "logprobs": True,
              "top_logprobs": 20, "frequency_penalty": 0, "presence_penalty": 0}


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def strict_binary_logprobs(response: dict, model: str) -> dict:
    """Reject absent labels, split labels, whitespace variants, and bad logits."""
    if response.get("model") != model:
        raise ValueError("Response model ID differs from the pinned requested model")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Expected exactly one completion choice")
    content = (choices[0].get("logprobs") or {}).get("content")
    if not isinstance(content, list) or len(content) != 1:
        raise ValueError("Expected exactly one generated answer-token position")
    generated = content[0].get("token")
    if generated not in ("True", "False"):
        raise ValueError("Generated answer is not an exact single-token True/False label")
    if (choices[0].get("message") or {}).get("content") != generated:
        raise ValueError("Generated text differs from its single answer token")
    alternatives = content[0].get("top_logprobs")
    if not isinstance(alternatives, list):
        raise ValueError("Answer-token alternatives are missing")
    labels = {}
    for alternative in alternatives:
        token = alternative.get("token")
        if isinstance(token, str) and token.strip() in ("True", "False"):
            if token not in ("True", "False"):
                raise ValueError("Whitespace label variant creates a tokenization ambiguity")
            if token in labels:
                raise ValueError("Duplicate label token in answer alternatives")
            raw_bytes = alternative.get("bytes")
            if raw_bytes is not None and raw_bytes != list(token.encode("utf-8")):
                raise ValueError("Reported token bytes do not match the exact label")
            value = alternative.get("logprob")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Label logprob is not numeric")
            if not math.isfinite(value) or value > 1e-8:
                raise ValueError("Label logprob must be finite and nonpositive")
            labels[token] = value
    if set(labels) != {"True", "False"}:
        raise ValueError("Both exact True and False token logprobs are required; no fallback is allowed")
    return {"score": normalized_binary_score(labels["True"], labels["False"]),
            "true_logprob": labels["True"], "false_logprob": labels["False"],
            "generated_token": generated, "response_id": response.get("id")}


def prepare_image(source: str, base_dir: Path) -> tuple[str, dict]:
    if not isinstance(source, str) or not source:
        raise ValueError("Image source must be a nonempty HTTP URL or local path")
    parsed = urlparse(source)
    if parsed.scheme in ("http", "https"):
        if not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("Invalid image URL or embedded credentials")
        return source, {"source": source, "source_kind": "remote_url",
                        "content_sha256": None, "input_dimensions": "unknown"}
    if parsed.scheme:
        raise ValueError("Only HTTP URLs and local image paths are supported")
    path = (base_dir / source).resolve()
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        dimensions = list(image.size)
        image_format = image.format
        image.verify()
    mime = Image.MIME.get(image_format)
    if mime not in ("image/jpeg", "image/png", "image/webp", "image/gif"):
        raise ValueError(f"Unsupported local image MIME type: {mime}")
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}", {"source": str(path),
            "source_kind": "local_base64", "content_sha256": hashlib.sha256(data).hexdigest(),
            "input_dimensions": dimensions}


def prepare_record(item: dict, base_dir: Path) -> dict:
    # Reuse strict alignment, candidate uniqueness, and label validation.
    prototype = dict(item, scores=[[0., 0., 0.]] * 20)
    query = CachedQuery.from_mapping(prototype)
    instruction = item.get("instruction")
    rewrites = item.get("rewrites")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Original instruction is required")
    if not isinstance(rewrites, list) or len(rewrites) != 2 or any(
            not isinstance(x, str) or not x.strip() for x in rewrites):
        raise ValueError("Exactly two supplied input-only rewrites are required")
    if len({instruction.strip(), *(x.strip() for x in rewrites)}) != 3:
        raise ValueError("Original and rewrites must be three distinct strings")
    provenance = item.get("rewrite_provenance", {})
    expected_hash = hashlib.sha256(instruction.encode()).hexdigest()
    if (provenance.get("source_query_id") != query.query_id
            or provenance.get("source_instruction_sha256") != expected_hash
            or provenance.get("benchmark_paraphrases_used") is not False
            or not isinstance(provenance.get("generator_id"), str)
            or not provenance["generator_id"]):
        raise ValueError("Rewrite provenance must identify this input, its text hash, generator, and no benchmark-paraphrase use")
    images = item.get("candidate_images")
    if not isinstance(images, dict) or set(images) != set(query.candidate_ids):
        raise ValueError("candidate_images must map exactly the 20 candidate IDs to images")
    reference_url, reference_provenance = prepare_image(item.get("reference_image"), base_dir)
    candidate_urls = {}
    image_provenance = {"reference": reference_provenance, "candidates": {}}
    for candidate in query.candidate_ids:
        candidate_urls[candidate], image_provenance["candidates"][candidate] = prepare_image(images[candidate], base_dir)
    return {"item": item, "query": query, "wordings": [instruction, *rewrites],
            "reference_url": reference_url, "candidate_urls": candidate_urls,
            "image_provenance": image_provenance,
            "record_fingerprint": fingerprint({"input": item, "images": image_provenance})}


def build_payload(prepared: dict, candidate: str, view: int,
                  model: str, seed: int) -> dict:
    return {"model": model, **GENERATION, "seed": seed,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": [
                             {"type": "text", "text": "Reference image:"},
                             {"type": "image_url", "image_url": {"url": prepared["reference_url"], "detail": "auto"}},
                             {"type": "text", "text": "Candidate image:"},
                             {"type": "image_url", "image_url": {"url": prepared["candidate_urls"][candidate], "detail": "auto"}},
                             {"type": "text", "text": "Modification instruction: " + prepared["wordings"][view] +
                              "\nDoes the candidate satisfy the request? Answer True or False."}]}]}


class VLMClient:
    def __init__(self, api_base: str, model: str, timeout: float = 120,
                 api_key: str | None = None, session=None):
        parsed = urlparse(api_base)
        if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("API base must be an HTTP URL without credentials, query, or fragment")
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.session = session if session is not None else requests.Session()
        if api_key:
            self.session.headers.update({"Authorization": "Bearer " + api_key})

    def verify_model(self) -> dict:
        response = self.session.get(self.api_base + "/models", timeout=self.timeout)
        response.raise_for_status()
        listing = response.json()
        models = [item.get("id") for item in listing.get("data", [])]
        if self.model not in models:
            raise ValueError("Pinned model ID is absent from GET /models")
        return {"requested_model": self.model, "available_model_ids": models}

    def score(self, payload: dict) -> dict:
        if payload.get("model") != self.model:
            raise ValueError("Payload model differs from the pinned model")
        started = time.monotonic()
        response = self.session.post(self.api_base + "/chat/completions", json=payload,
                                     timeout=self.timeout)
        response.raise_for_status()
        result = strict_binary_logprobs(response.json(), self.model)
        result["request_elapsed_seconds"] = time.monotonic() - started
        return result


def load_journal(path: Path, run_fingerprint: str) -> dict:
    rows = {}
    if not path.exists():
        return rows
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        row = json.loads(line)
        if row.get("run_fingerprint") != run_fingerprint:
            raise ValueError(f"Journal line {line_number} has conflicting provenance")
        key = (row.get("query_id"), row.get("candidate_id"), row.get("view_index"))
        if key in rows:
            raise ValueError(f"Duplicate successful judgment key at journal line {line_number}")
        result = row.get("result", {})
        score = result.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid resumed probability at journal line {line_number}")
        expected = normalized_binary_score(result["true_logprob"], result["false_logprob"])
        if not math.isclose(score, expected, abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError("Resumed score conflicts with its saved label logprobs")
        rows[key] = row
    return rows


def collect(prepared: list[dict], client: VLMClient, output: Path,
            input_sha256: str, seed: int = 586) -> dict:
    """Collect and resume successful judgments; failed requests never get scores."""
    if not prepared:
        raise ValueError("Prepared input list is empty")
    validate_cache([record["query"] for record in prepared])
    output.parent.mkdir(parents=True, exist_ok=True)
    provenance_path = output.with_suffix(output.suffix + ".provenance.json")
    journal_path = output.with_suffix(output.suffix + ".judgments.jsonl")
    failures_path = output.with_suffix(output.suffix + ".failures.jsonl")
    configuration = {"input_sha256": input_sha256, "api_base": client.api_base,
                     "model_id": client.model, "seed": seed, "generation": GENERATION,
                     "system_prompt": SYSTEM_PROMPT,
                     "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     "records": [{"query_id": record["query"].query_id,
                                  "record_fingerprint": record["record_fingerprint"],
                                  "image_provenance": record["image_provenance"]}
                                 for record in prepared],
                     "image_detail_requested": "auto",
                     "backend_image_resolution": "unknown; endpoint controls preprocessing",
                     "backend_checkpoint_revision": "unknown; model ID alone does not establish weight revision",
                     "rewrite_provenance_note": "Input-only declaration recorded; semantic equivalence requires review"}
    run_fingerprint = fingerprint(configuration)
    if provenance_path.exists():
        previous = json.loads(provenance_path.read_text())
        if previous.get("run_fingerprint") != run_fingerprint:
            raise ValueError("Existing cache provenance conflicts; use a distinct output path")
    elif journal_path.exists() or output.exists():
        raise ValueError("Existing output/journal lacks provenance; refusing unsafe resume")
    rows = load_journal(journal_path, run_fingerprint)
    # First request proves that a user-started endpoint advertises the pinned ID.
    model_check = client.verify_model()
    provenance_path.write_text(json.dumps({"run_fingerprint": run_fingerprint,
                                          "configuration": configuration,
                                          "model_check": model_check}, indent=2) + "\n")
    failures = 0
    requests_made = 0
    for record in prepared:
        query = record["query"]
        for candidate in query.candidate_ids:
            for view in range(3):
                key = (query.query_id, candidate, view)
                payload = build_payload(record, candidate, view, client.model, seed)
                payload_hash = fingerprint(payload)
                if key in rows:
                    if rows[key].get("payload_sha256") != payload_hash:
                        raise ValueError("Resumed judgment payload conflicts with current input")
                    continue
                requests_made += 1
                try:
                    result = client.score(payload)
                except (ValueError, requests.RequestException) as exc:
                    failures += 1
                    with failures_path.open("a") as handle:
                        handle.write(json.dumps({"run_fingerprint": run_fingerprint,
                            "query_id": query.query_id, "candidate_id": candidate,
                            "view_index": view, "payload_sha256": payload_hash,
                            "error_type": type(exc).__name__, "error": str(exc)}) + "\n")
                    continue
                row = {"run_fingerprint": run_fingerprint, "query_id": query.query_id,
                       "candidate_id": candidate, "view_index": view,
                       "payload_sha256": payload_hash, "result": result}
                with journal_path.open("a") as handle:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                rows[key] = row
    complete = []
    for record in prepared:
        query = record["query"]
        if any((query.query_id, candidate, view) not in rows
               for candidate in query.candidate_ids for view in range(3)):
            continue
        scores = [[rows[(query.query_id, candidate, view)]["result"]["score"]
                   for view in range(3)] for candidate in query.candidate_ids]
        result = {key: record["item"][key] for key in
                  ("query_id", "intent_id", "reference_group", "candidate_ids", "positives", "negatives")}
        result.update(scores=scores, run_fingerprint=run_fingerprint,
                      source_record_fingerprint=record["record_fingerprint"])
        CachedQuery.from_mapping(result)
        complete.append(result)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in complete))
    temporary.replace(output)
    return {"requested_inputs": len(prepared), "complete_inputs": len(complete),
            "new_judgment_requests": requests_made, "failed_requests_this_run": failures,
            "successful_cached_judgments": len(rows), "output": str(output),
            "run_fingerprint": run_fingerprint}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--api-key-env", help="Optional environment variable containing endpoint API key")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--seed", type=int, default=586)
    args = parser.parse_args()
    raw = args.inputs.read_bytes()
    prepared = []
    for line_number, line in enumerate(raw.decode().splitlines(), 1):
        if line.strip():
            try:
                prepared.append(prepare_record(json.loads(line), args.inputs.resolve().parent))
            except (ValueError, OSError, KeyError, TypeError) as exc:
                raise ValueError(f"Prepared input line {line_number}: {exc}") from exc
    api_key = None
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            parser.error("Requested API key environment variable is absent or empty")
    client = VLMClient(args.api_base, args.model, args.timeout, api_key)
    summary = collect(prepared, client, args.output, hashlib.sha256(raw).hexdigest(), args.seed)
    print(json.dumps(summary, indent=2))
    return 0 if summary["complete_inputs"] == summary["requested_inputs"] else 1


if __name__ == "__main__":
    sys.exit(main())
