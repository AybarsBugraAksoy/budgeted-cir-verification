"""Pure controller for Anchored Comparative Admission (ACA).

This module performs no model inference and has no relevance-label input.
Comparative observations must come from a separately logged future collector.
The invariants concern bounded ranking changes, not retrieval correctness.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence


LABELS = ("A", "B", "E", "N", "U")
CRITERIA = ("requested_change", "retained_constraints")
ORDERS = ("challenger_first", "incumbent_first")
VERSION = "aca-fixed-slot-v1"


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class ACAConfig:
    anchor_count: int = 20
    screen_count: int = 10
    nominee_limit: int = 3
    top_k: int = 10
    protected_prefix: int = 3
    min_label_mass: float = .90
    min_logit_margin: float = 0.

    def __post_init__(self):
        counts = (self.anchor_count, self.screen_count, self.nominee_limit,
                  self.top_k, self.protected_prefix)
        if (any(isinstance(x, bool) or not isinstance(x, int) for x in counts)
                or self.anchor_count != 20 or self.screen_count != 10 or self.top_k != 10
                or not 0 <= self.nominee_limit <= 3
                or not 0 <= self.protected_prefix <= self.top_k):
            raise ValueError("ACA v1 fixes20 anchors/10 screens/top10 and at most3 nominees")
        if not 0 <= finite_number(self.min_label_mass, "label mass threshold") <= 1:
            raise ValueError("Invalid format-support threshold")
        if finite_number(self.min_logit_margin, "logit margin threshold") < 0:
            raise ValueError("Logit margin threshold must be nonnegative")


@dataclass(frozen=True)
class Nomination:
    query_id: str
    challenger_id: str
    incumbent_id: str
    raw_proposed_rank: int
    incumbent_slot: int
    challenger_tail_position: int
    challenger_score: float

    @property
    def pair_id(self):
        return fingerprint({"version": VERSION, **asdict(self)})

    def to_mapping(self):
        return {**asdict(self), "pair_id": self.pair_id,
                "proposed_rank": self.incumbent_slot}


@dataclass(frozen=True)
class ACAPlan:
    query_id: str
    candidate_ids: tuple[str, ...]
    original_scores: tuple[float, ...]
    baseline_ranking: tuple[str, ...]
    nominations: tuple[Nomination, ...]
    config: ACAConfig

    def to_mapping(self):
        return {"version": VERSION, "query_id": self.query_id,
                "candidate_ids": list(self.candidate_ids),
                "original_scores": list(self.original_scores),
                "baseline_ranking": list(self.baseline_ranking),
                "config": asdict(self.config),
                "proposals": [p.to_mapping() for p in self.nominations]}

    @classmethod
    def from_mapping(cls, value: Mapping):
        plan = make_plan(value["query_id"], value["candidate_ids"],
                         value["original_scores"], ACAConfig(**value["config"]))
        if any(value.get(key) != item for key, item in plan.to_mapping().items()):
            raise ValueError("Serialized ACA plan differs from deterministic recomputation")
        return plan


def make_plan(query_id: str, candidate_ids: Sequence[str], original_scores: Sequence[float],
              config: ACAConfig | None = None) -> ACAPlan:
    """Freeze exact original-incumbent pairs before comparative inference.

    Highest challenger p0 has priority; duplicate proposed incumbent slots are
    skipped rather than silently redirected to a different comparison image.
    The baseline consists of original20's ranking followed by the retrieval tail.
    Inputs may include an unscored tail beyond30; it can never be nominated.
    """
    config = config or ACAConfig()
    ids = tuple(candidate_ids)
    if (not isinstance(query_id, str) or not query_id or len(ids) < 30
            or any(not isinstance(x, str) or not x for x in ids)
            or len(set(ids)) != len(ids) or len(original_scores) != 30):
        raise ValueError("Require nonempty query, unique candidate IDs and exactly30 original scores")
    scores = tuple(finite_number(x, "original score") for x in original_scores)
    if any(not 0 <= x <= 1 for x in scores):
        raise ValueError("Original scores must lie in[0,1]")
    anchors = sorted(range(20), key=lambda i: (-scores[i], i))
    baseline = tuple(ids[i] for i in anchors) + ids[20:]
    nominees, used_slots = [], set()
    for i in sorted(range(20, 30), key=lambda i: (-scores[i], i)):
        if len(nominees) >= config.nominee_limit:
            break
        # A later-retrieved candidate loses an exact score tie to an anchor.
        raw_rank = 1 + sum((-scores[j], j) < (-scores[i], i) for j in anchors)
        slot = max(raw_rank, config.protected_prefix + 1)
        if slot > config.top_k or slot in used_slots:
            continue
        incumbent = baseline[slot - 1]
        nominees.append(Nomination(query_id, ids[i], incumbent, raw_rank, slot, i + 1, scores[i]))
        used_slots.add(slot)
    return ACAPlan(query_id, ids, scores, baseline, tuple(nominees), config)


@dataclass(frozen=True)
class RelativeObservation:
    criterion: str
    order: str
    label_logits: tuple[float, ...]
    label_mass: float

    def __post_init__(self):
        if (self.criterion not in CRITERIA or self.order not in ORDERS
                or len(self.label_logits) != len(LABELS)
                or any(not math.isfinite(finite_number(x, "relative logit")) for x in self.label_logits)
                or not 0 <= finite_number(self.label_mass, "label mass") <= 1):
            raise ValueError("Invalid relative observation")

    @classmethod
    def from_mapping(cls, value: Mapping):
        criterion, order = value["criterion"], value["order"]
        logits = value["label_logits"]
        if criterion not in CRITERIA or order not in ORDERS or set(logits) != set(LABELS):
            raise ValueError("Invalid relative criterion, order or five-label logit set")
        values = tuple(finite_number(logits[label], "relative logit") for label in LABELS)
        mass = finite_number(value["label_mass"], "full-vocabulary label mass")
        # Match the scorer's bounded float32 normalization tolerance. The
        # original full-vocabulary support remains unchanged in its journal.
        if not 0 <= mass <= 1 + 1e-5:
            raise ValueError("Label mass must be full-vocabulary support in[0,1]")
        return cls(criterion, order, values, min(1., mass))

    @property
    def label(self):
        largest = max(self.label_logits)
        winners = [i for i, value in enumerate(self.label_logits) if value == largest]
        return LABELS[winners[0]] if len(winners) == 1 else "U"

    @property
    def margin(self):
        ordered = sorted(self.label_logits, reverse=True)
        return ordered[0] - ordered[1]

    @property
    def canonical_outcome(self):
        if self.label == "A":
            return "challenger" if self.order == "challenger_first" else "incumbent"
        if self.label == "B":
            return "incumbent" if self.order == "challenger_first" else "challenger"
        return {"E": "equal_satisfying", "N": "neither_satisfies", "U": "unclear"}[self.label]


@dataclass(frozen=True)
class ComparisonEvidence:
    pair_id: str
    query_id: str
    challenger_id: str
    incumbent_id: str
    observations: tuple[RelativeObservation, ...]

    @classmethod
    def from_mapping(cls, value: Mapping):
        observations = tuple(RelativeObservation.from_mapping(x) for x in value["observations"])
        keys = [(x.criterion, x.order) for x in observations]
        expected = {(criterion, order) for criterion in CRITERIA for order in ORDERS}
        if len(keys) != 4 or set(keys) != expected:
            raise ValueError("Require exactly both criteria in both physical image orders")
        return cls(*(value[k] for k in ("pair_id", "query_id", "challenger_id", "incumbent_id")), observations)


def assess(nomination: Nomination, evidence: ComparisonEvidence | None, config: ACAConfig):
    if evidence is None:
        return False, "missing_evidence"
    if (evidence.pair_id != nomination.pair_id or evidence.query_id != nomination.query_id
            or evidence.challenger_id != nomination.challenger_id
            or evidence.incumbent_id != nomination.incumbent_id):
        raise ValueError("Relative evidence does not identify the exact frozen incumbent/challenger pair")
    observations = {(v.criterion, v.order): v for v in evidence.observations}
    if len(observations) != 4 or set(observations) != {(c, o) for c in CRITERIA for o in ORDERS}:
        raise ValueError("Incomplete or duplicate comparative observations")
    if any(v.label_mass < config.min_label_mass for v in observations.values()):
        return False, "low_answer_format_mass"
    if any(v.margin < config.min_logit_margin for v in observations.values()):
        return False, "low_logit_margin"
    outcomes = []
    for criterion in CRITERIA:
        first, second = [observations[criterion, order].canonical_outcome for order in ORDERS]
        if first != second:
            return False, "order_inconsistent"
        if first in {"unclear", "neither_satisfies"}:
            return False, first
        if first == "incumbent":
            return False, "incumbent_preferred"
        outcomes.append(first)
    if "challenger" not in outcomes:
        return False, "no_strict_preference"
    return True, "weak_dominance_consistent"


def apply_evidence(plan: ACAPlan, evidence_by_pair: Mapping[str, ComparisonEvidence | Mapping | None]):
    expected = {p.pair_id for p in plan.nominations}
    if set(evidence_by_pair) - expected:
        raise ValueError("Unexpected comparative pair not present in the frozen nomination plan")
    ranking, decisions, observed = list(plan.baseline_ranking), [], 0
    used_slots = set()
    for nomination in plan.nominations:
        evidence = evidence_by_pair.get(nomination.pair_id)
        if isinstance(evidence, Mapping):
            evidence = ComparisonEvidence.from_mapping(evidence)
        accepted, reason = assess(nomination, evidence, plan.config)
        if evidence is not None:
            observed += len(evidence.observations)
        if accepted and nomination.incumbent_slot in used_slots:
            accepted, reason = False, "incumbent_slot_already_used"
        if accepted:
            i, j = nomination.incumbent_slot - 1, nomination.challenger_tail_position - 1
            if ranking[i] != nomination.incumbent_id or ranking[j] != nomination.challenger_id:
                raise ValueError("A planned replacement would displace a different image than was compared")
            ranking[i], ranking[j] = ranking[j], ranking[i]
            used_slots.add(nomination.incumbent_slot)
        decisions.append({**nomination.to_mapping(), "accepted": accepted, "reason": reason})
    planned = 4 * len(plan.nominations)
    assert len(ranking) == len(plan.candidate_ids) and set(ranking) == set(plan.candidate_ids)
    h = plan.config.protected_prefix
    assert tuple(ranking[:h]) == plan.baseline_ranking[:h]
    displaced = {d["incumbent_id"] for d in decisions if d["accepted"]}
    assert all(ranking[i] == cid for i, cid in enumerate(plan.baseline_ranking[:20])
               if cid not in displaced)
    return {
        "version": VERSION, "query_id": plan.query_id,
        "ranking": ranking, "baseline_ranking": list(plan.baseline_ranking),
        "decisions": decisions, "accepted_count": sum(d["accepted"] for d in decisions),
        "pointwise_judgments": 30, "relative_prompts_planned": planned,
        "relative_prompts_observed": observed,
        "ranking_prompts_planned": 30 + planned,
        "image_slots_planned": 60 + 3 * planned,
        "evidence_complete": observed == planned,
        "guarantee_scope": "Permutation, protected prefix and unchanged retained-anchor positions only; no AP or relevance guarantee",
    }
