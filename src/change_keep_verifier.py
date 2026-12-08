"""Fixed-program semantic channels using the original BF16 Qwen readout.

The original model loader is reused without changing its files or weights.
Each context checks only its declared predicates; no labels or candidate
scores participate in constructing the source program or prompt.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "scripts"))
import run_local_verifier as frozen
from change_keep_program import canonical_sha256,validate_program

CHANNELS=("change","keep","joint_forward","joint_reverse")
ANSWER_IDS={"True":2514,"False":4049}
ORDERS={"change":["requested_changes"],"keep":["required_keeps"],
        "joint_forward":["requested_changes","required_keeps"],
        "joint_reverse":["required_keeps","requested_changes"]}


def validate_prompt(prompt):
    if (prompt.get("schema_version")!="change_keep_prompt_v1" or prompt.get("labels")!=["True","False"]
            or prompt.get("answer_token_ids")!=ANSWER_IDS or set(prompt.get("channels",{}))!=set(CHANNELS)):
        raise ValueError("Semantic prompt schema, labels or channels changed")
    for channel in CHANNELS:
        row=prompt["channels"][channel]
        if (row.get("clause_order")!=ORDERS[channel] or not isinstance(row.get("system_prompt"),str)
                or not row["system_prompt"].strip() or not isinstance(row.get("user_template"),str)
                or row["user_template"].count("{instruction}")!=1 or row["user_template"].count("{clauses}")!=1):
            raise ValueError("Missing channel system/template or altered clause order")
        try:
            row["user_template"].format(instruction="source",clauses="predicates")
        except (KeyError,ValueError) as error:
            raise ValueError("Unexpected semantic user-template placeholder") from error
    for field in ("system_prompt","user_template"):
        if prompt["channels"]["joint_forward"][field]!=prompt["channels"]["joint_reverse"][field]:
            raise ValueError("Joint-order controls must differ only in predicate-group order")


def validate_context_program(context,program):
    projection={"query_id":context["query_id"],"component_id":context["component_id"],
                "reference_signature":context["reference_signature"],
                "reference_image_path":context["reference"],"instruction":context["instruction"]}
    validate_program(program,projection,require_review=True)
    if program["status"]!="ready" or context["program_sha256"]!=canonical_sha256(program):
        raise ValueError("Only the exact frozen ready program may generate new model contexts")
    channel=context["channel"]
    if channel not in CHANNELS:
        raise ValueError("Unknown semantic evidence channel")
    if channel in ("keep","joint_reverse") and not program["required_keeps"]:
        raise ValueError("An empty keep list must skip keep and joint_reverse model calls")


def predicate_text(program,order):
    blocks=[]
    for group in order:
        requirements=program[group]
        if not requirements:
            continue
        title="REQUESTED CHANGES" if group=="requested_changes" else "REQUIRED RETAINED PROPERTIES"
        lines=[title+":"]
        for index,row in enumerate(requirements,1):
            lines.extend([f"{index}. Predicate ({row['id']}): {row['predicate']}",
                          "   Supporting instruction span: "+row["instruction_span"]])
            if row["reference_observation"]:
                lines.append("   Explanatory reference observation (not an additional requirement): "+row["reference_observation"])
        blocks.append("\n".join(lines))
    if not blocks:
        raise ValueError("A scored channel needs at least one supported predicate")
    return "\n\n".join(blocks)


def messages(context,program,prompt):
    validate_prompt(prompt); validate_context_program(context,program)
    channel=prompt["channels"][context["channel"]]
    user=channel["user_template"].format(instruction=context["instruction"],
                                        clauses=predicate_text(program,channel["clause_order"]))
    return [{"role":"system","content":channel["system_prompt"]},
            {"role":"user","content":[{"type":"text","text":"Reference image:"},{"type":"image"},
                {"type":"text","text":"Candidate image:"},{"type":"image"},{"type":"text","text":user}]}]


def validate_result(result):
    fields=("score","margin","true_logit","false_logit","true_logprob","false_logprob",
            "full_vocab_logsumexp","label_mass","global_greedy_logit")
    if any(isinstance(result.get(k),bool) or not isinstance(result.get(k),(int,float))
           or not math.isfinite(result[k]) for k in fields):
        raise ValueError("Semantic answer evidence must contain finite numeric values")
    ids=result.get("label_token_ids",{})
    if set(ids)!={"True","False"} or len(set(ids.values()))!=2 or any(
            isinstance(v,bool) or not isinstance(v,int) or v<0 for v in ids.values()):
        raise ValueError("Actual answer token identities are invalid")
    vocabulary=result.get("full_vocab_size")
    if isinstance(vocabulary,bool) or not isinstance(vocabulary,int) or vocabulary<=max(ids.values()):
        raise ValueError("Missing full-vocabulary size")
    if (result.get("full_vocab_dtype")!="torch.bfloat16" or result.get("tf32_disabled") is not True
            or not isinstance(result.get("bf16_reduced_precision_reduction"),bool)):
        raise ValueError("The semantic pilot must retain the original BF16 execution profile")
    if abs(result["margin"]-(result["true_logit"]-result["false_logit"]))>1e-12:
        raise ValueError("Saved binary margin is inconsistent")
    score=frozen.normalized_binary_score(result["true_logit"],result["false_logit"])
    if not math.isclose(result["score"],score,rel_tol=0,abs_tol=1e-12):
        raise ValueError("Saved semantic support differs from actual answer logits")
    for label in ("true","false"):
        if abs(result[label+"_logprob"]-(result[label+"_logit"]-result["full_vocab_logsumexp"]))>2e-5:
            raise ValueError("Saved label log probability differs from full-vocabulary evidence")
    mass=math.exp(result["true_logprob"])+math.exp(result["false_logprob"])
    if not 0<=result["label_mass"]<=1+1e-5 or not math.isclose(result["label_mass"],mass,rel_tol=0,abs_tol=1e-6):
        raise ValueError("Saved actual answer-label mass is inconsistent")
    greedy=result.get("global_greedy_token_id")
    if (isinstance(greedy,bool) or not isinstance(greedy,int) or not 0<=greedy<vocabulary
            or result.get("global_greedy_is_allowed") is not (greedy in ids.values())
            or result["global_greedy_logit"]<max(result["true_logit"],result["false_logit"])-1e-6):
        raise ValueError("Invalid actual full-vocabulary greedy evidence")
    if greedy in ids.values():
        label=next(label.lower() for label,token in ids.items() if token==greedy)
        if abs(result["global_greedy_logit"]-result[label+"_logit"])>1e-6:
            raise ValueError("Allowed greedy token logit differs from the same recorded answer row")


def full_bf16_forward(model,inputs,ids,torch):
    if (model.training or model.lm_head.weight.dtype!=torch.bfloat16 or torch.backends.cuda.matmul.allow_tf32
            or getattr(model.lm_head,"bias",None) is not None):
        raise ValueError("Require the unchanged eval-mode BF16 model and TF32 disabled")
    bf16_reduction=bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    with torch.inference_mode():
        output=model(**inputs,use_cache=False,return_dict=True,logits_to_keep=1)
    logits=output.logits
    if (logits.dtype!=torch.bfloat16 or tuple(logits.shape[:2])!=(1,1)
            or logits.shape[-1]!=model.lm_head.weight.shape[0] or not bool(torch.isfinite(logits).all())):
        raise ValueError("Require one actual finite BF16 full-vocabulary answer vector")
    values=logits[0,0].float()
    if set(ids)!={"True","False"} or len(set(ids.values()))!=2 or any(
            isinstance(v,bool) or not isinstance(v,int) or not 0<=v<len(values) for v in ids.values()):
        raise ValueError("Invalid answer rows")
    true=float(values[ids["True"]].item()); false=float(values[ids["False"]].item())
    normalizer=float(torch.logsumexp(values,dim=0).item()); greedy=int(values.argmax().item())
    result={"score":frozen.normalized_binary_score(true,false),"margin":true-false,
            "true_logit":true,"false_logit":false,"true_logprob":true-normalizer,"false_logprob":false-normalizer,
            "full_vocab_logsumexp":normalizer,"label_mass":math.exp(true-normalizer)+math.exp(false-normalizer),
            "label_token_ids":dict(ids),"full_vocab_size":len(values),"full_vocab_dtype":str(logits.dtype),
            "global_greedy_token_id":greedy,"global_greedy_logit":float(values[greedy].item()),
            "global_greedy_is_allowed":greedy in ids.values(),"tf32_disabled":not torch.backends.cuda.matmul.allow_tf32,
            "bf16_reduced_precision_reduction":bf16_reduction}
    if bf16_reduction!=bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction):
        raise ValueError("Original BF16 reduction setting changed during semantic forward")
    validate_result(result)
    del output,logits,values
    return result


class ChangeKeepQwen(frozen.LocalQwen):
    def __init__(self,args,prompt):
        validate_prompt(prompt)
        super().__init__(args)
        self.prompt=prompt; self.max_input_tokens=args.max_input_tokens
        self.runtime["bf16_reduced_precision_reduction"]=bool(self.torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        self.runtime["tf32_allowed"]=bool(self.torch.backends.cuda.matmul.allow_tf32)

    def score_context(self,context,program):
        started=time.monotonic()
        source_messages=messages(context,program,self.prompt)
        text=self.processor.apply_chat_template(source_messages,tokenize=False,add_generation_prompt=True)
        ids=frozen.answer_token_ids(self.processor.tokenizer,text)
        if ids!=ANSWER_IDS:
            raise ValueError("Actual answer tokenization differs from frozen True/False row IDs")
        inputs=self.processor(text=[text],images=[self._image(Path(context["reference"])),self._image(Path(context["candidate"]))],
                              return_tensors="pt",padding=True,min_pixels=self.min_pixels,max_pixels=self.max_pixels)
        if not bool(inputs["attention_mask"][:,-1].all()):
            raise ValueError("The actual answer prefix must be the final nonpadding position")
        suffix=self.processor.tokenizer.encode(text,add_special_tokens=False)[-8:]
        if inputs["input_ids"][0,-len(suffix):].tolist()!=suffix:
            raise ValueError("Image processing changed the actual assistant answer suffix")
        tokens=int(inputs["attention_mask"].sum().item())
        if tokens>self.max_input_tokens:
            raise ValueError("Semantic context exceeds frozen maximum input length")
        grids=inputs["image_grid_thw"].tolist(); inputs=inputs.to(self.device)
        self.torch.cuda.synchronize(); preprocessing=time.monotonic()-started
        forward_started=time.monotonic()
        result=full_bf16_forward(self.model,inputs,ids,self.torch)
        self.torch.cuda.synchronize(); forward_seconds=time.monotonic()-forward_started
        result.update(input_tokens=tokens,image_grid_thw=grids,
                      rendered_prompt_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                      channel=context["channel"],program_sha256=context["program_sha256"])
        stats={"batch_size":1,"upstream_forward_count":1,"preprocessing_seconds":preprocessing,
               "gpu_forward_and_readout_seconds":forward_seconds,"total_scorer_wall_seconds":time.monotonic()-started,
               "peak_memory_allocated_bytes":self.torch.cuda.max_memory_allocated(),
               "peak_memory_reserved_bytes":self.torch.cuda.max_memory_reserved()}
        del inputs
        return result,stats
