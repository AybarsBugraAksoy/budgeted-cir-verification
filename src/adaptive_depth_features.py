"""Twelve frozen, pre-expansion signals for adaptive verification depth.

Only the twenty already observed original-instruction verifier supports and
the inexpensive retrieval top-fifty cosines may enter this module. The API
intentionally accepts no query identifiers, text, relevance labels, related
wording outputs, or verifier scores for candidates twenty-one through fifty.
The verifier supports are uncalibrated conditional True/False probabilities.
"""
from __future__ import annotations

import math
from typing import Sequence

ACTIONS = (20, 30, 40, 50)
FEATURE_NAMES = (
    "p0_max",
    "p0_mean",
    "p0_std",
    "p0_binary_entropy_mean",
    "p0_fraction_ge_0_5",
    "p0_sorted_rank10",
    "p0_gap_rank10_rank11",
    "p0_gap_rank1_rank2",
    "retrieval_gap20_21",
    "retrieval_gap20_50",
    "retrieval_gap1_20",
    "p0_retrieval_rank_correlation",
)
ENTROPY_CLIP = 1e-12


def finite_vector(values: Sequence[float], expected_size: int, name: str,
                  probability: bool = False) -> list[float]:
    if len(values) != expected_size:
        raise ValueError(f"{name} requires exactly {expected_size} entries")
    result = []
    for value in values:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            raise ValueError(f"{name} must contain finite numeric values")
        if probability and not 0 <= value <= 1:
            raise ValueError(f"{name} must lie within [0,1]")
        result.append(float(value))
    return result


def build_features(retrieval_scores: Sequence[float],
                   first20_scores: Sequence[float]) -> dict[str, float]:
    """Return the fixed feature order using only information available at K=20.

    Verifier ranks use decreasing p0 with the original retrieval index as
    tie-breaker. Correlation compares original indices 1..20 against the
    assigned verifier ranks 1..20, so perfect rank agreement is +1. Entropy
    is the average Bernoulli entropy in nats, with each p0 clipped only for
    that calculation. The standard deviation uses a population denominator.
    """
    retrieval = finite_vector(retrieval_scores, 50, "retrieval top50")
    p0 = finite_vector(first20_scores, 20, "first20 p0", probability=True)
    if any(left < right for left, right in zip(retrieval, retrieval[1:])):
        raise ValueError("Retrieval top50 cosines must be in descending order")
    order = sorted(range(20), key=lambda index: (-p0[index], index))
    sorted_p0 = [p0[index] for index in order]
    p0_mean = math.fsum(p0) / 20
    p0_std = math.sqrt(math.fsum((score - p0_mean) ** 2 for score in p0) / 20)
    entropies = []
    for score in p0:
        clipped = min(1 - ENTROPY_CLIP, max(ENTROPY_CLIP, score))
        entropies.append(-clipped * math.log(clipped)
                         - (1 - clipped) * math.log(1 - clipped))
    verifier_ranks = [0] * 20
    for rank, index in enumerate(order, start=1):
        verifier_ranks[index] = rank
    center = 10.5
    numerator = math.fsum((index + 1 - center) * (rank - center)
                          for index, rank in enumerate(verifier_ranks))
    denominator = math.sqrt(math.fsum((index + 1 - center) ** 2 for index in range(20))
                            * math.fsum((rank - center) ** 2 for rank in verifier_ranks))
    values = (
        sorted_p0[0],
        p0_mean,
        p0_std,
        math.fsum(entropies) / 20,
        sum(score >= 0.5 for score in p0) / 20,
        sorted_p0[9],
        sorted_p0[9] - sorted_p0[10],
        sorted_p0[0] - sorted_p0[1],
        retrieval[19] - retrieval[20],
        retrieval[19] - retrieval[49],
        retrieval[0] - retrieval[19],
        numerator / denominator,
    )
    result = dict(zip(FEATURE_NAMES, values))
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("A derived adaptive-depth feature is nonfinite")
    return result
