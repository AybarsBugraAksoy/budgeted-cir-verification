"""Three-image criterion scorer reusing the unchanged frozen Qwen loader.

This module does not implement candidate admission. It exposes all five actual
answer-token supports so the controller can abstain on ambiguity or bad format.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_local_verifier as frozen

LABELS = ("A", "B", "E", "N", "U")
CRITERIA = ("requested_change", "retained_constraints")
ORDERS = ("challenger_first", "incumbent_first")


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
        raise ValueError("Pairwise answer labels share token IDs")
    return result


def candidate_order(judgment: dict):
    order = judgment["order"]
    if order not in ORDERS:
        raise ValueError("Unknown candidate presentation order")
    challenger = judgment["challenger_id"], Path(judgment["challenger_image"])
    incumbent = judgment["incumbent_id"], Path(judgment["incumbent_image"])
    if challenger[0] == incumbent[0]:
        raise ValueError("A candidate cannot challenge itself")
    return (challenger, incumbent) if order == "challenger_first" else (incumbent, challenger)


def messages(judgment: dict, prompt: dict):
    if judgment["criterion"] not in CRITERIA:
        raise ValueError("Unknown fixed criterion")
    a, b = candidate_order(judgment)
    text = ("ORIGINAL modification instruction: " + judgment["instruction"]
            + "\nCriterion to evaluate: " + prompt["criteria"][judgment["criterion"]]
            + "\nCompare candidate A and candidate B using that criterion. "
              "Answer exactly A, B, E, N, or U.")
    return [
        {"role": "system", "content": prompt["system_prompt"]},
        {"role": "user", "content": [
            {"type": "text", "text": "Reference image:"}, {"type": "image"},
            {"type": "text", "text": "Candidate A:"}, {"type": "image"},
            {"type": "text", "text": "Candidate B:"}, {"type": "image"},
            {"type": "text", "text": text},
        ]},
    ]


def validate_result(result: dict, min_label_mass: float) -> None:
    for field in ("label_logits", "label_logprobs", "label_probabilities", "label_token_ids"):
        if set(result.get(field, {})) != set(LABELS):
            raise ValueError(f"Missing actual five-label support: {field}")
    logits = result["label_logits"]
    if any(not math.isfinite(x) for x in logits.values()):
        raise ValueError("Nonfinite pairwise label logits")
    if any(not math.isfinite(x) or x > 1e-5 for x in result["label_logprobs"].values()):
        raise ValueError("Invalid full-vocabulary label log probabilities")
    ids = list(result["label_token_ids"].values())
    if len(set(ids)) != 5 or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in ids):
        raise ValueError("Actual five answer-token IDs must be distinct nonnegative integers")
    partitions = [logits[k] - result["label_logprobs"][k] for k in LABELS]
    if max(partitions) - min(partitions) > 1e-4:
        raise ValueError("Logits and full-vocabulary log probabilities have inconsistent normalizers")
    normalizer = result.get("full_vocab_logsumexp")
    if not isinstance(normalizer, (int, float)) or not math.isfinite(normalizer):
        raise ValueError("Missing actual full-vocabulary logsumexp")
    if any(abs(result["label_logprobs"][k] - (logits[k] - normalizer)) > 2e-5 for k in LABELS):
        raise ValueError("Label log probabilities disagree with actual full-vocabulary logsumexp")
    if any(abs((result["label_logprobs"][a] - result["label_logprobs"][b])
               - (logits[a] - logits[b])) > 2e-5 for a in LABELS for b in LABELS):
        raise ValueError("Pairwise log-probability differences disagree with actual logit differences")
    peak = max(logits.values())
    weights = {k: math.exp(v - peak) for k, v in logits.items()}
    total = sum(weights.values())
    expected = {k: v / total for k, v in weights.items()}
    if any(not math.isclose(expected[k], result["label_probabilities"][k], abs_tol=1e-6) for k in LABELS):
        raise ValueError("Conditional label support does not match recorded logits")
    mass = sum(math.exp(x) for x in result["label_logprobs"].values())
    if not math.isclose(mass, result["label_mass"], abs_tol=1e-6):
        raise ValueError("Answer-label mass does not match full-vocabulary supports")
    if not 0 <= mass <= 1 + 1e-5:
        raise ValueError("Invalid answer-format label mass")
    if result["label"] not in LABELS or logits[result["label"]] != max(logits.values()):
        raise ValueError("Chosen five-label answer is not a recorded argmax")
    passed = mass >= min_label_mass and result["greedy_token_id"] in result["label_token_ids"].values()
    if result["format_guard_passed"] is not passed:
        raise ValueError("Answer-format guard inconsistent with actual token support")
    if result.get("image_count") != 3 or len(result.get("image_grid_thw", [])) != 3:
        raise ValueError("Every pairwise judgment must retain exactly three real images")
    if result.get("scoring_position") != "first answer token after generation prefix" or result.get("top_logprobs_truncation") is not False:
        raise ValueError("Pairwise scores must use full first-answer logits")


class PairwiseQwen(frozen.LocalQwen):
    def __init__(self, args, prompt):
        super().__init__(args)
        self.pairwise_prompt = prompt

    def score_pairwise_batch(self, judgments):
        started = time.monotonic()
        texts, images, token_ids, identities = [], [], [], []
        for judgment in judgments:
            a, b = candidate_order(judgment)
            text = self.processor.apply_chat_template(messages(judgment, self.pairwise_prompt),
                                                       tokenize=False, add_generation_prompt=True)
            token_ids.append(answer_token_ids(self.processor.tokenizer, text))
            texts.append(text)
            images.extend([self._image(Path(judgment["reference_image"])),
                           self._image(a[1]), self._image(b[1])])
            identities.append({"A": a[0], "B": b[0]})
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True,
                                min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        if not bool(inputs["attention_mask"][:, -1].all()):
            raise ValueError("Left padding must preserve the real assistant answer suffix")
        for i, text in enumerate(texts):
            suffix = self.processor.tokenizer.encode(text, add_special_tokens=False)[-8:]
            if inputs["input_ids"][i, -len(suffix):].tolist() != suffix:
                raise ValueError("Multimodal processing changed the assistant answer suffix")
        counts = inputs["attention_mask"].sum(dim=1).tolist()
        grids = inputs["image_grid_thw"].tolist()
        if len(grids) != len(judgments) * 3:
            raise ValueError("Image-grid alignment is not three images per judgment")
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
        logprobs = logits.log_softmax(dim=-1)
        normalizers = logits.logsumexp(dim=-1)
        results = []
        for i, ids in enumerate(token_ids):
            label_logits = {k: logits[i, ids[k]].item() for k in LABELS}
            label_logprobs = {k: logprobs[i, ids[k]].item() for k in LABELS}
            maximum = max(label_logits.values())
            weights = {k: math.exp(v - maximum) for k, v in label_logits.items()}
            total = sum(weights.values())
            probabilities = {k: v / total for k, v in weights.items()}
            mass = sum(math.exp(v) for v in label_logprobs.values())
            greedy_id = int(logits[i].argmax().item())
            result = {
                "label": max(LABELS, key=lambda k: label_logits[k]),
                "label_logits": label_logits, "label_logprobs": label_logprobs,
                "full_vocab_logsumexp": normalizers[i].item(),
                "label_probabilities": probabilities, "label_mass": mass,
                "label_token_ids": ids, "greedy_token_id": greedy_id,
                "greedy_token": self.processor.tokenizer.decode([greedy_id], skip_special_tokens=False),
                "format_guard_passed": mass >= self.pairwise_prompt["min_label_mass"] and greedy_id in ids.values(),
                "format_guard_scope": "Answer-format support only; not semantic correctness calibration",
                "candidate_label_map": identities[i], "input_tokens": counts[i],
                "image_grid_thw": grids[i * 3:i * 3 + 3], "image_count": 3,
                "visual_tokens_per_image": visual_counts[i * 3:i * 3 + 3],
                "visual_tokens": sum(visual_counts[i * 3:i * 3 + 3]),
                "spatial_merge_size": merge_size,
                "actual_prompt_sha256": frozen.digest(texts[i].encode()),
                "scoring_position": "first answer token after generation prefix",
                "top_logprobs_truncation": False,
            }
            validate_result(result, self.pairwise_prompt["min_label_mass"])
            results.append(result)
        stats = {
            "batch_size": len(judgments), "image_slots": 3 * len(judgments),
            "input_tokens": sum(counts), "image_grid_thw": grids,
            "visual_tokens": sum(visual_counts), "spatial_merge_size": merge_size,
            "preprocessing_seconds": preprocessing, "gpu_forward_seconds": forward,
            "peak_memory_allocated_bytes": self.torch.cuda.max_memory_allocated(),
            "peak_memory_reserved_bytes": self.torch.cuda.max_memory_reserved(),
        }
        del output, logits, logprobs, normalizers, inputs
        return results, stats
