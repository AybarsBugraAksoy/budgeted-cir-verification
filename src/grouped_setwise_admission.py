"""GCA: fixed grouped comparative admission using canonical choice pooling.

No model loading, annotation access or learned weights. This implements bounded
slot swaps; it does not guarantee AP, semantic correctness or calibrated risk.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

VERSION = "gca-fixed-groups-v1"
CANDIDATE_LABELS = tuple("ABCDEFGHI")
LABELS = CANDIDATE_LABELS + ("U",)
ABSTAIN = "<abstain>"
SLOTS = (1, 5, 10)
RANGES = ((21, 29), (29, 37), (37, 45))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


@dataclass(frozen=True)
class GCAConfig:
    order_seed: str = "gca-order-v1"
    min_label_mass: float = .90
    min_score_margin: float = 0.
    include_third_order: bool = False

    def __post_init__(self):
        if (not isinstance(self.order_seed, str) or not self.order_seed
                or not isinstance(self.include_third_order, bool)
                or not 0 <= number(self.min_label_mass, "label mass threshold") <= 1
                or number(self.min_score_margin, "pooled score margin") < 0):
            raise ValueError("Invalid GCA configuration")

    @property
    def orders(self):
        return ("forward", "reverse", "rotate") if self.include_third_order else ("forward", "reverse")


@dataclass(frozen=True)
class GCAGroup:
    group_id: str
    incumbent_slot: int
    incumbent_id: str
    challenger_ids: tuple[str, ...]
    forward_order: tuple[str, ...]
    include_third_order: bool = False

    @property
    def candidate_ids(self):
        return (self.incumbent_id,) + self.challenger_ids

    @property
    def orders(self):
        result = {"forward": self.forward_order, "reverse": self.forward_order[::-1]}
        if self.include_third_order:
            result["rotate"] = self.forward_order[1:] + self.forward_order[:1]
        return result

    def to_mapping(self):
        return {"group_id": self.group_id, "incumbent_slot": self.incumbent_slot,
                "incumbent_id": self.incumbent_id,
                "challenger_ids": list(self.challenger_ids),
                "candidate_ids": list(self.candidate_ids),
                "orders": {key: list(value) for key, value in self.orders.items()}}


@dataclass(frozen=True)
class GCAPlan:
    query_id: str
    candidate_ids: tuple[str, ...]
    anchor_scores: tuple[float, ...]
    baseline_ranking: tuple[str, ...]
    groups: tuple[GCAGroup, ...]
    config: GCAConfig

    def to_mapping(self):
        return {"version": VERSION, "query_id": self.query_id,
                "candidate_ids": list(self.candidate_ids), "anchor_scores": list(self.anchor_scores),
                "baseline_ranking": list(self.baseline_ranking),
                "config": asdict(self.config), "groups": [g.to_mapping() for g in self.groups]}

    @classmethod
    def from_mapping(cls, value):
        result = make_plan(value["query_id"], value["candidate_ids"], value["anchor_scores"],
                           GCAConfig(**value["config"]))
        if any(value.get(key) != item for key, item in result.to_mapping().items()):
            raise ValueError("Serialized GCA plan differs from exact recomputation")
        return result


def make_plan(query_id: str, candidate_ids: Sequence[str], anchor_scores: Sequence[float],
              config: GCAConfig | None = None):
    config = config or GCAConfig()
    ids = tuple(candidate_ids)
    if (not isinstance(query_id, str) or not query_id or len(ids) < 44
            or any(not isinstance(x, str) or not x or x == ABSTAIN for x in ids)
            or len(set(ids)) != len(ids) or len(anchor_scores) != 20):
        raise ValueError("Require query ID, at least44 unique candidates and exactly20 anchor scores")
    scores = tuple(number(value, "anchor score") for value in anchor_scores)
    if any(not 0 <= value <= 1 for value in scores):
        raise ValueError("Anchor scores must lie in[0,1]")
    anchor_order = sorted(range(20), key=lambda i: (-scores[i], i))
    baseline = tuple(ids[i] for i in anchor_order) + ids[20:]
    groups = []
    for index, (slot, (start, stop)) in enumerate(zip(SLOTS, RANGES)):
        gid = f"g{index}"
        incumbent, challengers = baseline[slot - 1], ids[start - 1:stop - 1]
        pool = (incumbent,) + challengers
        def hash_key(cid):
            source = f"{config.order_seed}:{query_id}:{gid}:{cid}"
            return hashlib.sha256(source.encode()).hexdigest(), cid
        forward = tuple(sorted(pool, key=hash_key))
        groups.append(GCAGroup(gid, slot, incumbent, challengers, forward, config.include_third_order))
    return GCAPlan(query_id, ids, scores, baseline, tuple(groups), config)


def expected_context(plan: GCAPlan, group_id: str, order: str):
    matches = [g for g in plan.groups if g.group_id == group_id]
    if len(matches) != 1 or order not in plan.config.orders:
        raise ValueError("Unplanned GCA group or presentation order")
    group = matches[0]
    physical = group.orders[order]
    value = {"query_id": plan.query_id, "group_id": group_id,
             "incumbent_id": group.incumbent_id, "incumbent_slot": group.incumbent_slot,
             "challenger_ids": list(group.challenger_ids), "order": order,
             "candidate_order": list(physical),
             "candidate_label_map": dict(zip(CANDIDATE_LABELS, physical))}
    return {**value, "context_id": fingerprint({"version": VERSION, **value})}


def _pool_group(plan: GCAPlan, group: GCAGroup, evidence: Mapping | None):
    if evidence is None:
        return {"accepted": False, "selected_candidate_id": None,
                "reason": "missing_evidence", "observed_contexts": 0}
    if evidence.get("query_id") != plan.query_id or evidence.get("group_id") != group.group_id:
        raise ValueError("Setwise evidence identifies another query/group")
    raw = evidence.get("observations", [])
    observations = {v["order"]: v for v in raw}
    if len(raw) != len(plan.config.orders) or set(observations) != set(plan.config.orders):
        raise ValueError("Require every planned presentation exactly once")
    canonical = {cid: [] for cid in group.candidate_ids}
    canonical[ABSTAIN] = []
    format_failure = False
    for order in plan.config.orders:
        value = observations[order]
        context = expected_context(plan, group.group_id, order)
        if any(value.get(key) != expected for key, expected in context.items()):
            raise ValueError("Observed context identity or candidate-label mapping differs from the frozen plan")
        logits = value.get("label_logits", {})
        if set(logits) != set(LABELS):
            raise ValueError("Missing one of the actual nine candidate logits or U")
        z = {key: number(logits[key], "choice logit") for key in LABELS}
        mass = number(value["label_mass"], "full-vocabulary label mass")
        if not 0 <= mass <= 1 + 1e-5 or not isinstance(value.get("greedy_is_allowed"), bool):
            raise ValueError("Invalid actual label support or greedy-token format flag")
        # Ten allowed labels can have mass>.9 while an outside token remains
        # largest. Therefore the actual full-vocabulary greedy flag is needed.
        if min(1., mass) < plan.config.min_label_mass or not value["greedy_is_allowed"]:
            format_failure = True
        peak = max(z.values())
        weights = {key: math.exp(z[key] - peak) for key in LABELS}
        total = math.fsum(weights.values())
        for label in CANDIDATE_LABELS:
            canonical[context["candidate_label_map"][label]].append(weights[label] / total)
        canonical[ABSTAIN].append(weights["U"] / total)
    scores = {key: math.fsum(values) / len(plan.config.orders) for key, values in canonical.items()}
    common = {"pooled_choice_scores": scores, "observed_contexts": len(raw)}
    if format_failure:
        return {**common, "accepted": False, "selected_candidate_id": None,
                "reason": "answer_format_guard"}
    largest = max(scores.values())
    winners = [key for key, value in scores.items() if value == largest]
    if len(winners) != 1:
        return {**common, "accepted": False, "selected_candidate_id": None, "reason": "pooled_tie"}
    winner = winners[0]
    ordered = sorted(scores.values(), reverse=True)
    margin = ordered[0] - ordered[1]
    common["score_margin"] = margin
    if winner == ABSTAIN:
        return {**common, "accepted": False, "selected_candidate_id": None, "reason": "abstain_choice"}
    if winner == group.incumbent_id:
        return {**common, "accepted": False, "selected_candidate_id": None, "reason": "incumbent_choice"}
    if margin < plan.config.min_score_margin:
        return {**common, "accepted": False, "selected_candidate_id": None, "reason": "low_pooled_margin"}
    return {**common, "accepted": True, "selected_candidate_id": winner,
            "reason": "unique_pooled_challenger"}


def apply_evidence(plan: GCAPlan, evidence_by_group: Mapping[str, Mapping | None]):
    # Dataclasses can be constructed directly or replaced. Recompute all source
    # ordering, slot identities and configuration before trusting core input.
    GCAPlan.from_mapping(plan.to_mapping())
    if set(evidence_by_group) - {g.group_id for g in plan.groups}:
        raise ValueError("Evidence includes a group absent from the frozen plan")
    ranking, decisions, observed = list(plan.baseline_ranking), [], 0
    for group in plan.groups:
        decision = _pool_group(plan, group, evidence_by_group.get(group.group_id))
        observed += decision["observed_contexts"]
        if decision["accepted"]:
            winner = decision["selected_candidate_id"]
            i, j = group.incumbent_slot - 1, plan.candidate_ids.index(winner)
            if ranking[i] != group.incumbent_id or ranking[j] != winner:
                raise ValueError("A GCA intervention would displace an image other than the compared incumbent")
            ranking[i], ranking[j] = ranking[j], ranking[i]
        decisions.append({"group_id": group.group_id, "incumbent_id": group.incumbent_id,
                          "incumbent_slot": group.incumbent_slot, **decision})
    planned = 3 * len(plan.config.orders)
    assert len(ranking) == len(plan.candidate_ids) and set(ranking) == set(plan.candidate_ids)
    replaced = {d["incumbent_slot"] - 1 for d in decisions if d["accepted"]}
    assert all(ranking[i] == cid for i, cid in enumerate(plan.baseline_ranking[:20]) if i not in replaced)
    return {"version": VERSION, "query_id": plan.query_id,
            "ranking": ranking, "baseline_ranking": list(plan.baseline_ranking),
            "decisions": decisions, "accepted_count": len(replaced),
            "pointwise_judgments": 20, "setwise_contexts_planned": planned,
            "setwise_contexts_observed": observed, "evidence_complete": planned == observed,
            "ranking_prompts_planned": 20 + planned,
            "image_presentations_planned": 40 + 10 * planned,
            "distinct_candidate_images_seen": 44,
            "guarantee_scope": "Full permutation, at most3 exact swaps and unchanged retained-anchor positions; no protected prefix, AP or semantic guarantee"}
