"""Source-grounded programs for an unvalidated change/keep verification pilot.

This module validates source alignment and the execution boundary. It cannot
certify whether a visual observation or semantic decomposition is correct.
Neither public labels nor candidate scores are part of the program API.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Mapping

SCHEMA_VERSION = "change_keep_program_v1"
STATUSES = {"ready", "fallback_original20"}
TOP_LEVEL_FIELDS = {
    "schema_version", "query_id", "component_id", "source", "requested_changes",
    "required_keeps", "unresolved", "status", "fallback_reason", "authoring", "review",
}
SOURCE_FIELDS = {
    "instruction", "instruction_sha256", "reference_signature", "reference_image_path",
    "reference_image_sha256", "projection_path", "projection_sha256",
}
REQUIREMENT_FIELDS = {
    "id", "predicate", "support_kind", "instruction_span", "span_start", "span_end",
    "reference_observation",
}
PROJECTION_FIELDS = {
    "query_id", "component_id", "reference_signature", "reference_image_path", "instruction",
}


def canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def instruction_sha256(instruction: str) -> str:
    return hashlib.sha256(instruction.encode("utf-8")).hexdigest()


def _text(value, name: str, empty: bool = False) -> None:
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise ValueError(f"{name} must be text")


def _digest(value, name: str) -> None:
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError(f"{name} must be a lowercase SHA256")


def validate_projection(source: Mapping) -> None:
    """Reject a program-authoring projection with any extra candidate fields."""
    if set(source) != PROJECTION_FIELDS:
        raise ValueError("Program authoring requires exactly the query-only projection fields")
    for name in PROJECTION_FIELDS:
        _text(source[name], name)


def make_requirement(identifier: str, predicate: str, instruction: str, span: str,
                     reference_observation: str = "") -> dict:
    """Make an explicit-source requirement; a reviewer still checks semantics."""
    start = instruction.find(span)
    if not span or start < 0:
        raise ValueError("Requirement support must be an exact nonempty instruction span")
    return {"id": identifier, "predicate": predicate, "support_kind": "explicit_instruction",
            "instruction_span": span, "span_start": start, "span_end": start + len(span),
            "reference_observation": reference_observation}


def validate_requirement(requirement: Mapping, instruction: str, kind: str) -> None:
    if not isinstance(requirement, Mapping) or set(requirement) != REQUIREMENT_FIELDS:
        raise ValueError(f"Malformed {kind} requirement")
    for name in ("id", "predicate", "instruction_span"):
        _text(requirement[name], name)
    _text(requirement["reference_observation"], "reference_observation", empty=True)
    if requirement["support_kind"] != "explicit_instruction":
        raise ValueError("Only instruction-supported hard requirements are allowed in this pilot")
    start, end = requirement["span_start"], requirement["span_end"]
    if (isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int)
            or not isinstance(end, int) or not 0 <= start < end <= len(instruction)
            or instruction[start:end] != requirement["instruction_span"]):
        raise ValueError("Requirement span does not match the original instruction")


def validate_program(program: Mapping, projection: Mapping,
                     reference_image_sha256: str | None = None,
                     raw_program: Mapping | None = None,
                     require_review: bool = False) -> None:
    """Validate provenance and structure without claiming semantic certification.

    Reference observations may explain an explicit span, but cannot create a
    hard property unsupported by that span. Semantic entailment is reviewed
    separately; a valid schema does not establish a faithful decomposition.
    """
    validate_projection(projection)
    if not isinstance(program, Mapping) or set(program) != TOP_LEVEL_FIELDS:
        raise ValueError("Unexpected program fields; labels/candidate information are forbidden")
    if program["schema_version"] != SCHEMA_VERSION or program["status"] not in STATUSES:
        raise ValueError("Unknown program schema or execution status")
    for name in ("query_id", "component_id"):
        if program[name] != projection[name]:
            raise ValueError("Program identity differs from the source projection")
    source = program["source"]
    if not isinstance(source, Mapping) or set(source) != SOURCE_FIELDS:
        raise ValueError("Unexpected program source fields")
    for name in ("instruction", "reference_signature", "reference_image_path"):
        if source[name] != projection[name]:
            raise ValueError("Program source differs from the original projection")
    if source["instruction_sha256"] != instruction_sha256(projection["instruction"]):
        raise ValueError("Original instruction hash changed")
    for name in ("instruction_sha256", "reference_image_sha256", "projection_sha256"):
        _digest(source[name], name)
    _text(source["projection_path"], "projection_path")
    if reference_image_sha256 is not None and source["reference_image_sha256"] != reference_image_sha256:
        raise ValueError("Reference image bytes changed")
    identifiers = []
    for name in ("requested_changes", "required_keeps"):
        if not isinstance(program[name], list):
            raise ValueError("Program requirements must be lists")
        for requirement in program[name]:
            validate_requirement(requirement, projection["instruction"], name)
            identifiers.append(requirement["id"])
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Every requirement needs a unique identity")
    if not isinstance(program["unresolved"], list):
        raise ValueError("Unresolved source issues must be listed explicitly")
    blocks = False
    for issue in program["unresolved"]:
        if (not isinstance(issue, Mapping) or set(issue) != {"issue", "blocks_execution"}
                or not isinstance(issue["blocks_execution"], bool)):
            raise ValueError("Malformed unresolved source issue")
        _text(issue["issue"], "unresolved issue")
        blocks |= issue["blocks_execution"]
    _text(program["fallback_reason"], "fallback_reason", empty=True)
    if program["status"] == "ready":
        if blocks or not program["requested_changes"] or program["fallback_reason"]:
            raise ValueError("Ready programs need changes, no blocking ambiguity and no fallback reason")
    elif not program["fallback_reason"].strip():
        raise ValueError("Fallback must record why the original20 scorer is retained")
    authoring = program["authoring"]
    if (not isinstance(authoring, Mapping)
            or authoring.get("method") != "AI-authored from source-only projection and reference image"
            or authoring.get("independent_human_certification") is not False
            or authoring.get("new_neural_planning_calls") != 0
            or authoring.get("planning_latency_measured") is not False):
        raise ValueError("Authoring provenance must not imply measured automated or human-certified planning")
    review = program["review"]
    if not isinstance(review, Mapping) or review.get("independent_human_review") is not False:
        raise ValueError("Review provenance must explicitly distinguish AI from human review")
    if require_review:
        expected = "accepted_ai_source_only" if program["status"] == "ready" else "fallback_ai_source_only"
        if review.get("status") != expected or not isinstance(review.get("notes"), list) or not review["notes"]:
            raise ValueError("Execution requires an explicit source-only review record")
        if raw_program is not None and review.get("raw_program_sha256") != canonical_sha256(raw_program):
            raise ValueError("Raw authored program changed after review")


def channel_instructions(program: Mapping) -> dict[str, str | None]:
    """Prepare evidence-channel text; the actual scorer remains a later study."""
    if program["status"] != "ready":
        return {"change": None, "keep": None}
    original = program["source"]["instruction"]
    change = "\n".join(f"- {item['predicate']}" for item in program["requested_changes"])
    keep = "\n".join(f"- {item['predicate']}" for item in program["required_keeps"])
    return {
        "change": f"Original modification instruction: {original}\n"
                  f"Check only these requested changes, using reference and candidate:\n{change}\n"
                  "Does the candidate satisfy every listed change? Answer True or False.",
        "keep": (f"Original modification instruction: {original}\n"
                 f"Check only these required retained properties, using reference and candidate:\n{keep}\n"
                 "Does the candidate retain every listed property? Answer True or False.") if keep else None,
    }


def judgment_budget(program: Mapping, candidate_count: int = 20) -> int:
    if isinstance(candidate_count, bool) or not isinstance(candidate_count, int) or candidate_count < 1:
        raise ValueError("Candidate count must be a positive integer")
    return candidate_count * (1 + int(program["status"] == "ready" and bool(program["required_keeps"])))


def combine_supports(program: Mapping, change_support: float,
                     keep_support: float | None = None) -> float:
    """Fixed minimum heuristic, explicitly not a calibrated joint probability."""
    if program["status"] != "ready":
        raise ValueError("Fallback programs must execute original20 rather than semantic channels")
    for value in (change_support, keep_support) if keep_support is not None else (change_support,):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Support must be finite and within [0,1]")
    if program["required_keeps"]:
        if keep_support is None:
            raise ValueError("A required keep channel was not scored")
        return min(change_support, keep_support)
    if keep_support is not None:
        raise ValueError("An empty keep program must skip the keep judgment")
    return float(change_support)
