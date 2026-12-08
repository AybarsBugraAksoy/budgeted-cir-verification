"""Three answer-head readouts from one unchanged BF16 Qwen forward.

Only the selected two-token readout arithmetic changes. The original full
vocabulary logits are retained, so kernel-shape effects can be distinguished
from the selected-row BF16 versus FP32 comparison. No score is manufactured
from the historical cache and no model parameter is changed.
"""
from __future__ import annotations

import base64
import hashlib
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_local_verifier as frozen

READOUT_NAMES = ("full_bf16", "two_row_bf16", "two_row_fp32")


def binary_readout(true_logit, false_logit):
    if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x)
           for x in (true_logit, false_logit)):
        raise ValueError("Answer logits must be finite numbers")
    true_logit, false_logit = float(true_logit), float(false_logit)
    return {"true_logit": true_logit, "false_logit": false_logit,
            "margin": true_logit-false_logit,
            "score": frozen.normalized_binary_score(true_logit, false_logit)}


def tensor_bytes(tensor, torch):
    """Serialize exact BF16 bit patterns in explicitly little-endian order."""
    if tensor.dtype != torch.bfloat16:
        raise ValueError("Only original BF16 tensors may enter the state proof")
    return tensor.detach().to("cpu").contiguous().view(torch.int16).numpy().astype("<i2",copy=False).tobytes()


def tensor_hash(tensor, torch):
    return hashlib.sha256(tensor_bytes(tensor,torch)).hexdigest()


def tensor_payload(tensor,torch):
    raw=tensor_bytes(tensor,torch)
    return {"dtype":"bfloat16","shape":list(tensor.shape),"byteorder":"little",
            "base64":base64.b64encode(raw).decode("ascii"),"sha256":hashlib.sha256(raw).hexdigest()}


def validate_payload(payload,expected_shape):
    if (payload.get("dtype")!="bfloat16" or payload.get("shape")!=expected_shape
            or payload.get("byteorder")!="little"):
        raise ValueError("Unexpected BF16 tensor payload shape/dtype/byteorder")
    try:
        raw=base64.b64decode(payload["base64"],validate=True)
    except Exception as error:
        raise ValueError("Invalid actual BF16 tensor byte encoding") from error
    if len(raw)!=2*math.prod(expected_shape) or hashlib.sha256(raw).hexdigest()!=payload.get("sha256"):
        raise ValueError("BF16 tensor bytes do not match shape or recorded SHA256")
    return raw


def validate_result(result):
    if set(result.get("readouts", {})) != set(READOUT_NAMES):
        raise ValueError("Exactly three declared paired readouts are required")
    for name, values in result["readouts"].items():
        if set(values) != {"true_logit", "false_logit", "margin", "score"}:
            raise ValueError(f"Incomplete readout {name}")
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in values.values()):
            raise ValueError("Every saved readout value must be a finite number")
        expected = binary_readout(values["true_logit"], values["false_logit"])
        if any(not math.isclose(values[k], expected[k], rel_tol=0, abs_tol=1e-12)
               for k in expected):
            raise ValueError(f"Inconsistent margin or support in {name}")
    ids = result.get("label_token_ids", {})
    if set(ids) != {"True", "False"} or len(set(ids.values())) != 2 or any(
            isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in ids.values()):
        raise ValueError("True and False must have distinct nonnegative token IDs")
    vocabulary = result.get("full_vocab_size")
    if isinstance(vocabulary, bool) or not isinstance(vocabulary, int) or vocabulary <= max(ids.values()):
        raise ValueError("Invalid full vocabulary size")
    for key in ("full_vocab_logsumexp", "true_logprob", "false_logprob", "label_mass", "global_greedy_logit"):
        value = result.get(key)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"Missing or nonfinite vocabulary evidence: {key}")
    baseline = result["readouts"]["full_bf16"]
    for label in ("true", "false"):
        if abs(result[label+"_logprob"]-(baseline[label+"_logit"]-result["full_vocab_logsumexp"])) > 2e-5:
            raise ValueError("Label log probability does not match actual full vocabulary normalizer")
    mass = math.exp(result["true_logprob"])+math.exp(result["false_logprob"])
    if not 0 <= result["label_mass"] <= 1+1e-5 or not math.isclose(result["label_mass"],mass,rel_tol=0,abs_tol=1e-6):
        raise ValueError("Invalid actual answer-label mass")
    greedy = result.get("global_greedy_token_id")
    if isinstance(greedy,bool) or not isinstance(greedy,int) or not 0 <= greedy < vocabulary:
        raise ValueError("Invalid full-vocabulary greedy answer")
    if result.get("global_greedy_is_allowed") is not (greedy in ids.values()):
        raise ValueError("Greedy label guard is inconsistent")
    if result["global_greedy_logit"] < max(baseline["true_logit"],baseline["false_logit"])-1e-6:
        raise ValueError("Recorded greedy logit is smaller than an actual answer logit")
    for key in ("same_hidden_state", "tf32_disabled", "fp32_autocast_disabled", "head_bias_is_none"):
        if result.get(key) is not True:
            raise ValueError(f"Paired arithmetic invariant failed: {key}")
    if not isinstance(result.get("bf16_reduced_precision_reduction"),bool) or result.get("bf16_reduced_precision_reduction_unchanged") is not True:
        raise ValueError("Original BF16 reduction setting must be observed and preserved")
    expected_dtypes = {"full_vocab_dtype":"torch.bfloat16", "hidden_dtype":"torch.bfloat16",
                       "row_bf16_dtype":"torch.bfloat16", "row_fp32_dtype":"torch.float32"}
    if any(result.get(k) != v for k,v in expected_dtypes.items()):
        raise ValueError("Paired readout dtype contract changed")
    shape = result.get("hidden_shape", [])
    if len(shape) != 3 or shape[:2] != [1,1] or isinstance(shape[2],bool) or not isinstance(shape[2],int) or shape[2] < 1:
        raise ValueError("The captured hidden state must be one final token of one input")
    for key in ("hidden_sha256", "weight_rows_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", result.get(key,"")):
            raise ValueError(f"Missing original BF16 tensor identity proof: {key}")
    validate_payload(result.get("hidden_state",{}),shape)
    if result["hidden_state"]["sha256"]!=result["hidden_sha256"]:
        raise ValueError("Final-token hidden-state bytes disagree with paired identity hash")


def paired_head_forward(model, inputs, label_ids, torch):
    """Run the original model exactly once, with a finally-removed prehook.

    This low-level function also supports a BF16 CPU toy model for numerical
    tests. The actual collector obtains its CUDA-only model through the frozen
    LocalQwen initializer. No tensors or model weights are promoted in place.
    """
    if model.training or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Need eval mode and TF32 disabled before paired scoring")
    bf16_reduction=bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    if not hasattr(model, "lm_head") or model.lm_head.weight.dtype != torch.bfloat16:
        raise ValueError("The unmodified answer head must use BF16 weights")
    if getattr(model.lm_head,"bias",None) is not None:
        raise ValueError("The frozen Qwen answer head must have no bias")
    if set(label_ids) != {"True","False"} or len(set(label_ids.values())) != 2:
        raise ValueError("Need distinct True/False output rows")
    synchronize_model = (lambda: torch.cuda.synchronize(model.lm_head.weight.device)) if model.lm_head.weight.is_cuda else (lambda: None)
    captured = []
    def capture(module, arguments):
        if len(arguments) != 1:
            raise ValueError("Unexpected answer-head argument signature")
        hidden = arguments[0]
        if (hidden.ndim != 3 or tuple(hidden.shape[:2]) != (1,1)
                or hidden.dtype != torch.bfloat16 or hidden.device != module.weight.device
                or hidden.shape[-1] != module.weight.shape[1]):
            raise ValueError("Unexpected final-token BF16 hidden-state shape, dtype or device")
        captured.append(hidden.detach().clone())
    handle = model.lm_head.register_forward_pre_hook(capture)
    synchronize_model(); forward_started=time.monotonic()
    try:
        with torch.inference_mode():
            output = model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1)
    finally:
        handle.remove()
    synchronize_model(); upstream_seconds=time.monotonic()-forward_started
    if len(captured) != 1:
        raise ValueError("Exactly one original answer-head invocation must be observed")
    hidden = captured[0]
    full = output.logits
    if full.dtype != torch.bfloat16 or tuple(full.shape[:2]) != (1,1):
        raise ValueError("Expected actual full-vocabulary BF16 last-token logits")
    if full.shape[-1] != model.lm_head.weight.shape[0] or not bool(torch.isfinite(full).all()):
        raise ValueError("Invalid full-vocabulary logits")
    ids = [label_ids["True"],label_ids["False"]]
    if any(isinstance(x,bool) or not isinstance(x,int) or not 0 <= x < full.shape[-1] for x in ids):
        raise ValueError("Invalid selected token rows")
    weights = model.lm_head.weight[ids,:].detach()
    synchronize = (lambda: torch.cuda.synchronize(hidden.device)) if hidden.is_cuda else (lambda: None)
    synchronize(); started = time.monotonic()
    with torch.inference_mode(), torch.autocast(device_type=hidden.device.type, enabled=False):
        narrow_bf16 = torch.nn.functional.linear(hidden, weights)
    synchronize(); bf16_seconds = time.monotonic()-started
    started = time.monotonic()
    with torch.inference_mode(), torch.autocast(device_type=hidden.device.type, enabled=False):
        narrow_fp32 = torch.nn.functional.linear(hidden.float(), weights.float())
    synchronize(); fp32_seconds = time.monotonic()-started
    if narrow_bf16.dtype != torch.bfloat16 or narrow_fp32.dtype != torch.float32:
        raise ValueError("Selected-head outputs used unexpected arithmetic dtypes")
    values = full[0,0].float()
    logsum = float(torch.logsumexp(values,dim=0).item())
    true, false = (float(values[token].item()) for token in ids)
    greedy = int(values.argmax().item())
    result = {
        "readouts": {"full_bf16":binary_readout(true,false),
                     "two_row_bf16":binary_readout(*[float(x) for x in narrow_bf16[0,0].float().tolist()]),
                     "two_row_fp32":binary_readout(*[float(x) for x in narrow_fp32[0,0].tolist()])},
        "label_token_ids":dict(label_ids), "full_vocab_size":int(values.shape[0]),
        "full_vocab_logsumexp":logsum,"true_logprob":true-logsum,"false_logprob":false-logsum,
        "label_mass":math.exp(true-logsum)+math.exp(false-logsum),
        "global_greedy_token_id":greedy,"global_greedy_logit":float(values[greedy].item()),
        "global_greedy_is_allowed":greedy in ids,"full_vocab_dtype":str(full.dtype),
        "hidden_shape":list(hidden.shape),"hidden_dtype":str(hidden.dtype),"hidden_device":str(hidden.device),
        "hidden_sha256":tensor_hash(hidden,torch),"weight_rows_sha256":tensor_hash(weights,torch),
        "hidden_state":tensor_payload(hidden,torch),
        "same_hidden_state":True,"tf32_disabled":not torch.backends.cuda.matmul.allow_tf32,
        "fp32_autocast_disabled":True,"head_bias_is_none":True,
        "bf16_reduced_precision_reduction":bf16_reduction,
        "bf16_reduced_precision_reduction_unchanged":bf16_reduction==bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
        "row_bf16_dtype":str(narrow_bf16.dtype),"row_fp32_dtype":str(narrow_fp32.dtype),
    }
    validate_result(result)
    del output, full, values, hidden, weights, narrow_bf16, narrow_fp32
    return result, {"two_row_bf16_seconds":bf16_seconds,"two_row_fp32_seconds":fp32_seconds,
                    "instrumented_upstream_forward_seconds":upstream_seconds,
                    "upstream_forward_count":1,"readout_count":3}


class PairedPrecisionQwen(frozen.LocalQwen):
    def score_precision(self, judgment):
        started=time.monotonic()
        messages=[{"role":"system","content":frozen.SYSTEM_PROMPT},
                  {"role":"user","content":[
                      {"type":"text","text":"Reference image:"},{"type":"image"},
                      {"type":"text","text":"Candidate image:"},{"type":"image"},
                      {"type":"text","text":"Modification instruction: "+judgment["instruction"]+
                       "\nDoes the candidate satisfy the request? Answer True or False."}]}]
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        ids=frozen.answer_token_ids(self.processor.tokenizer,text)
        if self.head_weights is None:
            rows=self.model.lm_head.weight[[ids["True"],ids["False"]],:].detach()
            self.head_weights={"label_token_ids":dict(ids),"bias":None,
                               "rows":tensor_payload(rows,self.torch)}
            if self.head_weights_callback is not None:
                self.head_weights_callback(self.head_weights)
        elif self.head_weights["label_token_ids"]!=ids:
            raise ValueError("Answer row identities changed within a worker")
        inputs=self.processor(text=[text],images=[self._image(Path(judgment["reference"])),
                                                self._image(Path(judgment["candidate"]))],
                              return_tensors="pt",padding=True,min_pixels=self.min_pixels,max_pixels=self.max_pixels)
        if not bool(inputs["attention_mask"][:,-1].all()):
            raise ValueError("The final input position must be the real assistant answer boundary")
        suffix=self.processor.tokenizer.encode(text,add_special_tokens=False)[-8:]
        if inputs["input_ids"][0,-len(suffix):].tolist()!=suffix:
            raise ValueError("Multimodal processing changed the actual answer prefix")
        tokens=int(inputs["attention_mask"].sum().item())
        if tokens > self.max_input_tokens:
            raise ValueError("Input exceeds frozen maximum token length")
        grids=inputs["image_grid_thw"].tolist()
        inputs=inputs.to(self.device)
        self.torch.cuda.synchronize()
        preprocessing=time.monotonic()-started
        forward_started=time.monotonic()
        result,stats=paired_head_forward(self.model,inputs,ids,self.torch)
        if result["weight_rows_sha256"]!=self.head_weights["rows"]["sha256"]:
            raise ValueError("Answer weights changed during collection")
        self.torch.cuda.synchronize()
        elapsed=time.monotonic()-forward_started
        result.update(input_tokens=tokens,image_grid_thw=grids)
        stats.update(preprocessing_seconds=preprocessing,
                     paired_forward_and_evidence_seconds=elapsed,
                     total_scorer_wall_seconds=time.monotonic()-started,
                     peak_memory_allocated_bytes=self.torch.cuda.max_memory_allocated(),
                     peak_memory_reserved_bytes=self.torch.cuda.max_memory_reserved())
        del inputs
        return result,stats

    def __init__(self,args):
        super().__init__(args)
        self.max_input_tokens=args.max_input_tokens
        self.head_weights=None
        self.head_weights_callback=None
        self.runtime["bf16_reduced_precision_reduction"]=bool(self.torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        self.runtime["float32_matmul_precision"]=self.torch.get_float32_matmul_precision()
        self.runtime["tf32_allowed"]=bool(self.torch.backends.cuda.matmul.allow_tf32)
