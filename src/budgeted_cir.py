"""Frozen-score replay of fixed-budget composed-image retrieval policies.

The cache contains all three scores to make policy comparisons reproducible.
Selectors receive only the first two scores. Ground truth is accessed only by
evaluation, never by a policy. No external packages are required.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


POLICIES = (
    "retrieval", "original", "two_view", "random", "entropy", "disagreement",
    "boundary", "head_margin", "rank_impact", "uniform",
)
HEAD_MARGIN_TAU = 0.1  # Prespecified probability-gap scale, not a fitted parameter.


@dataclass(frozen=True)
class CachedQuery:
    query_id: str
    intent_id: str
    reference_group: str
    candidate_ids: tuple[str, ...]
    scores: tuple[tuple[float, float, float], ...]
    positives: frozenset[str]
    negatives: frozenset[str]

    @classmethod
    def from_mapping(cls, item: Mapping) -> "CachedQuery":
        required = ("query_id", "intent_id", "reference_group", "candidate_ids",
                    "scores", "positives", "negatives")
        missing = [key for key in required if key not in item]
        if missing:
            raise ValueError(f"Missing cache fields: {missing}")
        for name in ("query_id", "intent_id", "reference_group"):
            if not isinstance(item[name], str) or not item[name]:
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("candidate_ids", "positives", "negatives"):
            if not isinstance(item[name], (list, tuple)):
                raise ValueError(f"{name} must be an array")
            if any(not isinstance(x, str) or not x for x in item[name]):
                raise ValueError(f"{name} must contain nonempty strings")
            if len(set(item[name])) != len(item[name]):
                raise ValueError(f"Duplicate image signature in {name}")
        candidates = tuple(item["candidate_ids"])
        if len(candidates) != 20:
            raise ValueError("Each cache record must contain exactly 20 candidates")
        if len(item["scores"]) != 20:
            raise ValueError("scores must align with all 20 candidate_ids")
        scores = []
        for row in item["scores"]:
            if not isinstance(row, (list, tuple)) or len(row) != 3:
                raise ValueError("Each candidate requires three cached scores")
            if any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) or not 0 <= x <= 1 for x in row):
                raise ValueError("Scores must be finite probabilities in [0,1]")
            scores.append(tuple(float(x) for x in row))
        positives = frozenset(item["positives"])
        negatives = frozenset(item["negatives"])
        if positives & negatives:
            raise ValueError("A signature cannot be both positive and negative")
        if not positives:
            raise ValueError("No known eligible gallery positives: AP is undefined")
        return cls(item["query_id"], item["intent_id"], item["reference_group"],
                   candidates, tuple(scores), positives, negatives)


@dataclass(frozen=True)
class PolicyResult:
    ranking: tuple[str, ...]
    selected_indices: tuple[int, ...]
    final_scores: tuple[float, ...]
    verifier_calls: int


def normalized_binary_score(true_logit: float, false_logit: float) -> float:
    """Stable P(True)/(P(True)+P(False)); inputs must be actual label logits.

    This does not infer missing label logits from a top-logprobs list. A model
    adapter must obtain both labels at the same answer-token position and
    validate their tokenization before calling this function.
    """
    if not math.isfinite(true_logit) or not math.isfinite(false_logit):
        raise ValueError("Both answer-label logits must be finite")
    delta = true_logit - false_logit
    if delta >= 0:
        return 1.0 / (1.0 + math.exp(-delta))
    exp_delta = math.exp(delta)
    return exp_delta / (1.0 + exp_delta)


def select_rechecks(first_two: Sequence[Sequence[float]], policy: str,
                    count: int = 10, seed: int = 0, k: int = 10) -> tuple[int, ...]:
    """Select using only observed scores; ties resolve by initial retrieval rank."""
    n = len(first_two)
    if n != 20 or count < 0 or count > n or not 1 <= k < n:
        raise ValueError("Expected 20 candidates, valid count, and 1 <= k < 20")
    if any(len(row) != 2 for row in first_two):
        raise ValueError("Selectors must receive exactly two scores per candidate")
    if any(not math.isfinite(x) or not 0 <= x <= 1
           for row in first_two for x in row):
        raise ValueError("Invalid observed probability")
    means = [(row[0] + row[1]) / 2 for row in first_two]
    disagreement = [abs(row[0] - row[1]) for row in first_two]
    order = sorted(range(n), key=lambda i: (-means[i], i))
    if policy == "random":
        return tuple(sorted(random.Random(seed).sample(range(n), count)))
    if policy == "entropy":
        # Bernoulli entropy is monotonic in distance from 0.5.
        priority = [-abs(m - .5) for m in means]
    elif policy == "disagreement":
        priority = disagreement
    elif policy == "boundary":
        cutoff = (means[order[k-1]] + means[order[k]]) / 2
        priority = [-abs(m - cutoff) for m in means]
    elif policy == "head_margin":
        # AMBER-inspired pointwise control, not an AMBER reproduction.
        # Every candidate has exactly two observations, so its observation
        # penalty is constant and does not change selection order.
        priority = [0.] * n
        for position, candidate in enumerate(order):
            neighbors = order[max(0, position-1):position] + order[position+1:position+2]
            gap = min(abs(means[candidate] - means[neighbor]) for neighbor in neighbors)
            rank = position + 1
            priority[candidate] = 1 / math.log2(rank+1) / (1 + gap / HEAD_MARGIN_TAU)
    elif policy == "rank_impact":
        ranks = {candidate: rank for rank, candidate in enumerate(order, 1)}

        def utility(rank: int) -> float:
            return 1 / rank if rank <= k else 0.0

        priority = []
        for i in range(n):
            # If third view equals either observed score, the updated mean is
            # m +/- D/6. This is a heuristic interval, not a confidence bound.
            radius = disagreement[i] / 6
            impact = 0.0
            if radius > 0:
                for j in range(n):
                    if i == j:
                        continue
                    crossing_weight = max(0., 1. - abs(means[i] - means[j]) / radius)
                    impact += crossing_weight * abs(utility(ranks[i]) - utility(ranks[j]))
            priority.append(disagreement[i] * impact)
    else:
        raise ValueError(f"Unsupported recheck policy: {policy}")
    if policy == "rank_impact":
        return tuple(sorted(range(n), key=lambda i: (-priority[i], -disagreement[i], i))[:count])
    return tuple(sorted(range(n), key=lambda i: (-priority[i], i))[:count])


def rerank(query: CachedQuery, policy: str, seed: int = 0,
           recheck_count: int = 10) -> PolicyResult:
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    if not 0 <= recheck_count <= 20:
        raise ValueError("recheck_count must be between 0 and 20")
    if policy == "retrieval":
        # Scores retain initial order; retrieval itself needs no VLM judgments.
        final = [float(20-i) for i in range(20)]
        selected = ()
        calls = 0
    elif policy == "original":
        final = [row[0] for row in query.scores]
        selected = ()
        calls = 20
    else:
        final = [(row[0] + row[1]) / 2 for row in query.scores]
        if policy == "two_view":
            selected = ()
        elif policy == "uniform":
            selected = tuple(range(20))
        else:
            # Passing a sliced copy prevents access to cached third scores.
            selected = select_rechecks([row[:2] for row in query.scores], policy,
                                       recheck_count, seed)
        for i in selected:
            final[i] = sum(query.scores[i]) / 3
        calls = 40 + len(selected)
    order = sorted(range(20), key=lambda i: (-final[i], i))
    return PolicyResult(tuple(query.candidate_ids[i] for i in order), tuple(selected),
                        tuple(final), calls)


def third_check_diagnostic(query: CachedQuery, policy: str,
                           count: int = 10, seed: int = 0) -> dict:
    """Evaluation-only utility of each candidate's extra check in isolation.

    A cache makes counterfactual judgments available. Compare the full
    two-view ranking with each one-candidate update, holding other scores fixed.
    This measures the value of selection signals rather than assuming high
    disagreement means useful correction. These deltas are not additive and
    labels must never enter the deployed selector.
    """
    baseline = rerank(query, "two_view")
    baseline_ap = average_precision_at_k(baseline.ranking, query.positives)
    selected = set(select_rechecks([row[:2] for row in query.scores], policy, count, seed))
    candidates = []
    for i in range(20):
        scores = list(baseline.final_scores)
        scores[i] = sum(query.scores[i]) / 3
        order = sorted(range(20), key=lambda j: (-scores[j], j))
        ranking = [query.candidate_ids[j] for j in order]
        delta = average_precision_at_k(ranking, query.positives) - baseline_ap
        candidates.append({"candidate_id": query.candidate_ids[i], "initial_rank": i+1,
                           "disagreement": abs(query.scores[i][0] - query.scores[i][1]),
                           "selected": i in selected, "isolated_ap10_delta": delta})
    chosen = [row for row in candidates if row["selected"]]
    return {"baseline_ap10": baseline_ap,
            "selected_helpful": sum(row["isolated_ap10_delta"] > 0 for row in chosen),
            "selected_harmful": sum(row["isolated_ap10_delta"] < 0 for row in chosen),
            "selected_neutral": sum(row["isolated_ap10_delta"] == 0 for row in chosen),
            "available_helpful": sum(row["isolated_ap10_delta"] > 0 for row in candidates),
            "candidates": candidates}


def average_precision_at_k(ranking: Sequence[str], positives: Iterable[str],
                           k: int = 10) -> float:
    positives = set(positives)
    if not positives:
        raise ValueError("AP requires at least one known eligible gallery positive")
    if k <= 0:
        raise ValueError("k must be positive")
    if len(set(ranking)) != len(ranking):
        raise ValueError("Duplicate retrieved signature would inflate AP")
    hits = 0
    total = 0.0
    for rank, signature in enumerate(ranking[:k], 1):
        if signature in positives:
            hits += 1
            total += hits / rank
    return total / min(k, len(positives))


def evaluate_ranking(query: CachedQuery, ranking: Sequence[str], k: int = 10) -> dict:
    if len(ranking) != 20 or set(ranking) != set(query.candidate_ids):
        raise ValueError("A reranking must preserve the shared 20-candidate shortlist")
    positives = query.positives
    negatives = query.negatives
    top = ranking[:k]
    shortlist_hits = len(set(query.candidate_ids) & positives)
    return {
        "ap10": average_precision_at_k(ranking, positives, k),
        "explicit_negative_rate10": sum(x in negatives for x in top) / k,
        "unjudged_rate10": sum(x not in positives and x not in negatives for x in top) / k,
        "shortlist_hit20": float(shortlist_hits > 0),
        "shortlist_positive_recall20": shortlist_hits / len(positives),
        "shortlist_ap10_ceiling": min(k, shortlist_hits) / min(k, len(positives)),
    }


def validate_cache(queries: Sequence[CachedQuery]) -> None:
    if not queries:
        raise ValueError("Cache is empty")
    ids = [q.query_id for q in queries]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate query IDs")
    intents = defaultdict(list)
    for q in queries:
        intents[q.intent_id].append(q)
    for intent, variants in intents.items():
        if len({q.reference_group for q in variants}) != 1:
            raise ValueError(f"Intent {intent} crosses reference groups")
        if len({(q.positives, q.negatives) for q in variants}) != 1:
            raise ValueError(f"Intent {intent} has inconsistent labels across wordings")


def aggregate_intents(queries: Sequence[CachedQuery], metrics: Mapping[str, Mapping]) -> dict:
    """Equal-weight wordings within each intent, then equal-weight intents."""
    validate_cache(queries)
    expected = {q.query_id for q in queries}
    if set(metrics) != expected:
        raise ValueError("Every intended query must have exactly one metric record")
    intents = defaultdict(list)
    for q in queries:
        intents[q.intent_id].append(q)
    result = {}
    for intent, variants in intents.items():
        rows = [metrics[q.query_id] for q in variants]
        aps = [r["ap10"] for r in rows]
        result[intent] = {
            "reference_group": variants[0].reference_group,
            "wordings": len(variants),
            "mean_ap10": sum(aps) / len(aps),
            "worst_wording_ap10": min(aps),
            "ap10_range": max(aps) - min(aps),
            **{key: sum(r[key] for r in rows) / len(rows)
               for key in rows[0] if key != "ap10"},
        }
    return result


def summarize(intents: Mapping[str, Mapping]) -> dict:
    if not intents:
        raise ValueError("No intents to summarize")
    keys = [key for key in next(iter(intents.values()))
            if key not in ("reference_group", "wordings")]
    return {key: sum(row[key] for row in intents.values()) / len(intents) for key in keys}


def paired_group_bootstrap(first: Mapping[str, Mapping], second: Mapping[str, Mapping],
                           metric: str = "worst_wording_ap10", replicates: int = 2000,
                           seed: int = 0) -> dict:
    """Percentile interval of first minus second, resampling reference clusters.

    Draw G clusters with replacement and include every intent of each cluster.
    The statistic keeps equal intent weighting; unequal cluster sizes therefore
    produce varying bootstrap denominator sizes. All methods stay paired.
    """
    if not first or set(first) != set(second):
        raise ValueError("Paired comparison requires identical nonempty intent sets")
    if replicates < 2:
        raise ValueError("At least two bootstrap replicates are required")
    groups = defaultdict(list)
    differences = []
    for intent, row in first.items():
        if row["reference_group"] != second[intent]["reference_group"]:
            raise ValueError("Paired reference groups differ")
        difference = row[metric] - second[intent][metric]
        groups[row["reference_group"]].append(difference)
        differences.append(difference)
    group_ids = sorted(groups)
    rng = random.Random(seed)
    samples = []
    for _ in range(replicates):
        values = []
        for _ in group_ids:
            values.extend(groups[rng.choice(group_ids)])
        samples.append(sum(values) / len(values))
    samples.sort()

    def quantile(p: float) -> float:
        index = (len(samples) - 1) * p
        lower = math.floor(index)
        upper = math.ceil(index)
        return samples[lower] + (samples[upper] - samples[lower]) * (index - lower)

    return {"difference": sum(differences) / len(differences),
            "ci95": [quantile(.025), quantile(.975)],
            "reference_groups": len(group_ids), "intents": len(differences),
            "bootstrap_replicates": replicates, "bootstrap_seed": seed,
            "interval_warning": "Few reference clusters" if len(group_ids) < 20 else None}
