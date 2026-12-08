"""Ten-image setwise readout using the unchanged frozen Qwen initializer.

Every result retains actual full-vocabulary first-answer support. Admission is a
separate controller decision; this module does not manufacture relevance scores.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_local_verifier as frozen

CANDIDATE_LABELS = tuple("ABCDEFGHI")
LABELS = (*CANDIDATE_LABELS, "U")
ORDERS = ("forward", "reverse")


def answer_token_ids(tokenizer, prefix: str) -> dict[str, int]:
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    result = {}
    for label in LABELS:
        standalone = tokenizer.encode(label, add_special_tokens=False)
        full = tokenizer.encode(prefix + label, add_special_tokens=False)
        if (len(standalone) != 1 or full != prefix_ids + standalone
                or tokenizer.decode(standalone, skip_special_tokens=False) != label):
            raise ValueError(f"{label} is not one exact token at the actual answer boundary")
        result[label] = standalone[0]
    if len(set(result.values())) != len(LABELS):
        raise ValueError("Setwise answer labels share token IDs")
    return result


def candidate_order(context: dict):
    if context["order"] not in ORDERS:
        raise ValueError("Unknown setwise presentation order")
    candidates = context["candidate_order"]
    if (len(candidates) != 9 or len(set(candidates)) != 9
            or set(context["candidate_images"]) != set(candidates)
            or context["candidate_label_map"] != dict(zip(CANDIDATE_LABELS, candidates))):
        raise ValueError("Exactly nine distinct actual candidates and their position labels are required")
    challengers = context["challenger_ids"]
    if (len(challengers) != 8 or len(set(challengers)) != 8
            or set(challengers) | {context["incumbent_id"]} != set(candidates)
            or context["incumbent_id"] in challengers):
        raise ValueError("Candidate context must contain its exact incumbent and eight distinct challengers")
    return [(cid, Path(context["candidate_images"][cid])) for cid in candidates]


def messages(context: dict, prompt: dict):
    candidates = candidate_order(context)
    content = [{"type": "text", "text": "Reference image:"}, {"type": "image"}]
    for label, _ in zip(CANDIDATE_LABELS, candidates):
        content.extend([{"type": "text", "text": f"Candidate {label}:"}, {"type": "image"}])
    content.append({"type": "text", "text": "ORIGINAL modification instruction: " + context["instruction"]
                    + "\nChoose the candidate best satisfying the complete request. "
                      "Answer exactly A, B, C, D, E, F, G, H, I, or U."})
    return [{"role": "system", "content": prompt["system_prompt"]},
            {"role": "user", "content": content}]


def validate_result(result: dict, min_label_mass: float) -> None:
    for field in ("label_logits", "label_logprobs", "label_probabilities", "label_token_ids"):
        if set(result.get(field, {})) != set(LABELS):
            raise ValueError(f"Missing actual ten-label support: {field}")
    logits, logprobs = result["label_logits"], result["label_logprobs"]
    if any(not math.isfinite(x) for x in logits.values()):
        raise ValueError("Nonfinite setwise label logits")
    if any(not math.isfinite(x) or x > 1e-5 for x in logprobs.values()):
        raise ValueError("Invalid full-vocabulary label log probabilities")
    ids = list(result["label_token_ids"].values())
    if len(set(ids)) != len(LABELS) or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in ids):
        raise ValueError("Actual ten answer-token IDs must be distinct nonnegative integers")
    normalizer = result.get("full_vocab_logsumexp")
    if not isinstance(normalizer, (int, float)) or not math.isfinite(normalizer):
        raise ValueError("Missing actual full-vocabulary logsumexp")
    if any(abs(logprobs[k] - (logits[k] - normalizer)) > 2e-5 for k in LABELS):
        raise ValueError("Label log probabilities disagree with actual full-vocabulary logsumexp")
    if any(abs((logprobs[a] - logprobs[b]) - (logits[a] - logits[b])) > 2e-5
           for a in LABELS for b in LABELS):
        raise ValueError("Pairwise log-probability differences disagree with actual logit differences")
    peak = max(logits.values())
    weights = {k: math.exp(v - peak) for k, v in logits.items()}
    total = sum(weights.values())
    if any(not math.isclose(weights[k] / total, result["label_probabilities"][k], abs_tol=1e-6)
           for k in LABELS):
        raise ValueError("Conditional label support does not match recorded logits")
    mass = sum(math.exp(x) for x in logprobs.values())
    if not math.isclose(mass, result["label_mass"], abs_tol=1e-6) or not 0 <= mass <= 1 + 1e-5:
        raise ValueError("Invalid full-vocabulary answer-label mass")
    if result["label"] not in LABELS or logits[result["label"]] != peak:
        raise ValueError("Chosen ten-label answer is not a recorded argmax")
    greedy = result["greedy_token_id"]
    if isinstance(greedy, bool) or not isinstance(greedy, int) or greedy < 0:
        raise ValueError("Invalid actual full-vocabulary greedy token ID")
    allowed = greedy in ids
    greedy_logit = result.get("greedy_logit")
    greedy_logprob = result.get("greedy_logprob")
    if (not isinstance(greedy_logit, (int, float)) or not math.isfinite(greedy_logit)
            or not isinstance(greedy_logprob, (int, float)) or not math.isfinite(greedy_logprob)
            or greedy_logit < peak
            or abs(greedy_logprob - (greedy_logit - normalizer)) > 2e-5):
        raise ValueError("Actual vocabulary greedy support is inconsistent with full logits")
    if allowed:
        greedy_label = next(k for k in LABELS if result["label_token_ids"][k] == greedy)
        if logits[greedy_label] != greedy_logit:
            raise ValueError("Allowed global greedy token is not an actual label argmax")
    if result.get("greedy_is_allowed") is not allowed:
        raise ValueError("Actual full-vocabulary greedy-label membership changed")
    if result["format_guard_passed"] is not (mass >= min_label_mass and allowed):
        raise ValueError("Answer-format guard must require BOTH label mass and allowed global greedy token")
    if result.get("image_count") != 10 or len(result.get("image_grid_thw", [])) != 10:
        raise ValueError("Every setwise judgment must retain exactly ten real images")
    if result.get("scoring_position") != "first answer token after generation prefix" or result.get("top_logprobs_truncation") is not False:
        raise ValueError("Setwise scores must use full first-answer logits")


class SetwiseQwen(frozen.LocalQwen):
    def __init__(self, args, prompt):
        super().__init__(args)
        self.setwise_prompt = prompt
        self.max_input_tokens = args.max_input_tokens

    def score_setwise_batch(self, contexts):
        if len(contexts) != 1:
            raise ValueError("The frozen ten-image runtime probe requires batch size one")
        started = time.monotonic()
        texts, images, token_ids, identities = [], [], [], []
        for context in contexts:
            candidates = candidate_order(context)
            text = self.processor.apply_chat_template(messages(context, self.setwise_prompt),
                                                       tokenize=False, add_generation_prompt=True)
            token_ids.append(answer_token_ids(self.processor.tokenizer, text))
            texts.append(text)
            images.append(self._image(Path(context["reference_image"])))
            images.extend(self._image(path) for _, path in candidates)
            identities.append(dict(zip(CANDIDATE_LABELS, (cid for cid, _ in candidates))))
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True,
                                min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        if not bool(inputs["attention_mask"][:, -1].all()):
            raise ValueError("Padding must preserve the actual assistant answer suffix")
        for i, text in enumerate(texts):
            suffix = self.processor.tokenizer.encode(text, add_special_tokens=False)[-8:]
            if inputs["input_ids"][i, -len(suffix):].tolist() != suffix:
                raise ValueError("Multimodal processing changed the actual assistant answer suffix")
        counts = inputs["attention_mask"].sum(dim=1).tolist()
        if max(counts) > self.max_input_tokens:
            raise ValueError("Actual expanded context exceeds the frozen engineering token cap")
        grids = inputs["image_grid_thw"].tolist()
        if len(grids) != len(contexts) * 10:
            raise ValueError("Image-grid alignment is not ten images per context")
        merge_size = int(self.model.config.vision_config.spatial_merge_size)
        if merge_size < 1:
            raise ValueError("Invalid checkpoint visual-token spatial merge size")
        visual_counts = [math.prod(grid) // (merge_size ** 2) for grid in grids]
        inputs = inputs.to(self.device)
        self.torch.cuda.synchronize()
        preprocessing = time.monotonic() - started
        forward_started = time.monotonic()
        with self.torch.inference_mode():
            output = self.model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1)
        self.torch.cuda.synchronize()
        forward = time.monotonic() - forward_started
        logits = output.logits[:, -1, :].float()
        if not bool(self.torch.isfinite(logits).all()):
            raise ValueError("Nonfinite first-answer vocabulary logits")
        logprobs, normalizers = logits.log_softmax(dim=-1), logits.logsumexp(dim=-1)
        results = []
        for i, ids in enumerate(token_ids):
            label_logits = {k: logits[i, ids[k]].item() for k in LABELS}
            label_logprobs = {k: logprobs[i, ids[k]].item() for k in LABELS}
            maximum = max(label_logits.values())
            weights = {k: math.exp(v - maximum) for k, v in label_logits.items()}
            total = sum(weights.values())
            mass = sum(math.exp(v) for v in label_logprobs.values())
            greedy_id = int(logits[i].argmax().item())
            allowed = greedy_id in ids.values()
            result = {
                "label": max(LABELS, key=lambda k: label_logits[k]),
                "label_logits": label_logits, "label_logprobs": label_logprobs,
                "full_vocab_logsumexp": normalizers[i].item(),
                "label_probabilities": {k: v / total for k, v in weights.items()}, "label_mass": mass,
                "label_token_ids": ids, "greedy_token_id": greedy_id,
                "greedy_logit": logits[i, greedy_id].item(),
                "greedy_logprob": logprobs[i, greedy_id].item(),
                "greedy_token": self.processor.tokenizer.decode([greedy_id], skip_special_tokens=False),
                "greedy_is_allowed": allowed,
                "format_guard_passed": mass >= self.setwise_prompt["min_label_mass"] and allowed,
                "format_guard_scope": self.setwise_prompt["format_guard_scope"],
                "candidate_label_map": identities[i], "input_tokens": counts[i],
                "image_grid_thw": grids[i * 10:i * 10 + 10], "image_count": 10,
                "visual_tokens_per_image": visual_counts[i * 10:i * 10 + 10],
                "visual_tokens": sum(visual_counts[i * 10:i * 10 + 10]), "spatial_merge_size": merge_size,
                "actual_prompt_sha256": frozen.digest(texts[i].encode()),
                "scoring_position": "first answer token after generation prefix", "top_logprobs_truncation": False,
            }
            validate_result(result, self.setwise_prompt["min_label_mass"])
            results.append(result)
        stats = {"batch_size": len(contexts), "image_slots": 10 * len(contexts),
                 "input_tokens": sum(counts), "image_grid_thw": grids,
                 "visual_tokens": sum(visual_counts), "spatial_merge_size": merge_size,
                 "preprocessing_seconds": preprocessing, "gpu_forward_seconds": forward,
                 "peak_memory_allocated_bytes": self.torch.cuda.max_memory_allocated(),
                 "peak_memory_reserved_bytes": self.torch.cuda.max_memory_reserved()}
        del output, logits, logprobs, normalizers, inputs
        return results, stats
