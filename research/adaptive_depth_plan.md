# Adaptive verification depth: frozen development feasibility plan

Group 12 · 23 November 2026 · Version 1

## Question and architecture

Can a small controller identify which composed-image-retrieval inputs deserve more candidate verification? Frozen LinCIR retrieves 50 candidates. The original Qwen pointwise verifier always scores candidates 1–20. A ridge controller uses twelve observable features to choose 20, 30, 40 or 50 total candidates. The same verifier scores the additional prefix, if any. All scored candidates are sorted globally by their original-instruction scores; ties use initial retrieval order. No position or candidate is protected.

This is a new, implemented hypothesis test within the existing verification-budget problem. All public development labels and pointwise scores were previously observed during project design. Local freezing before this router's outputs prevents silent retuning; it does not create untouched data, external preregistration or independent confirmation. The previously observed 96-input supplement is retrospective and excluded from tuning.

## Observable feature boundary

Only an input's own first twenty original-instruction verifier scores and first fifty retrieval similarities may enter inference. Other wordings, candidate identities, component identities, public labels and verifier scores at ranks 21–50 are forbidden as predictors. Those late scores are used only to replay actions and calculate training/evaluation outcomes.

The twelve features, in fixed order, are p0_max; p0_mean; p0_std (population); p0_binary_entropy_mean (natural logarithm, probabilities clipped to [1e-12,1−1e-12]); p0_fraction_ge_0_5; p0_sorted_rank10; p0_gap_rank10_rank11; p0_gap_rank1_rank2; retrieval_gap20_21; retrieval_gap20_50; retrieval_gap1_20; p0_retrieval_rank_correlation. The last is Pearson correlation of original ranks 1–20 and verifier ranks 1–20, with score ties broken by original rank. Perfect order agreement is +1. These are model-support statistics, not calibrated correctness probabilities.

## Model and selection

Fit three ridge regressions predicting AP@10(K)−AP@10(20) for K=30,40,50. K20's predicted gain is zero. Standardize each feature using training rows only, with population standard deviation below 1e-12 replaced by one. The intercept is unpenalized. The normal equations use X'X+n*alpha*I on the standardized non-intercept predictors. Alpha is one of 0.01, 0.1, 1, 10. Unknown images receive no known-positive AP credit; they are not converted into confirmed-negative training annotations.

Choose the smallest K within 1e-12 of maximum predicted gain minus price*(K−20)/30. Price is one of 0, 0.005, 0.01, 0.02, 0.04 AP units. These settings are selected only by inner grouped validation. Among eligible settings choose lowest mean K, then highest mean AP, lowest negative exposure, larger alpha, lower price. Eligibility requires inner mean AP at least Original50−0.01, mean component minimum-wording AP at least Original50−0.01, and explicit-negative exposure at most Original50+0.005. If no setting meets all constraints, use fixed50. Do not replace failed constraints with a favorable posthoc configuration.

## Splits and controls

Use all 216 development inputs, 36 reference components with six native wordings each. Outer six folds each hold six whole components. Sort components by SHA256(salt + ':' + component_id), then distribute round-robin. Salt is adaptive-depth-outer-v1. Within each outer training set use five grouped folds with salt adaptive-depth-inner-v1:{outer_index}, using zero-based indices. Standardization and regression are refit inside every split. Held-out components supply no labels or later scores to the trained router.

Report all fixed depths, an inner-selected fixed-depth comparator using the same constraints, and a matched-cost blind allocation. For the latter, within each outer test fold, uniformly apply every observed six-wording action vector to each recipient component (wordings ordered by query ID). Average outcomes over the six possible vectors. This is the exact expected random permutation of whole component action vectors; it preserves the action histogram and expected cost while removing the query-specific association. Compute minimum-wording AP separately for each assigned vector before averaging. It is a diagnostic conditional on observed actions, not an operational policy with preknown depth frequencies.

Refit a final research artifact by applying the same selection rule to six grouped OOF folds on all development components with salt adaptive-depth-final-v1, then train on all 36. Apply it unchanged to the already observed 96-input supplement. Its one wording per component cannot support a six-wording robustness result. This retrospective result cannot select or rescue the primary method.

Also report the label-only action oracle, which picks the best observed AP among the four depths separately for each input (ties choose cheaper depth). It is an impossible inference-time diagnostic without a budget cap, not an achieved method, routing control, or feasibility criterion.

## Metrics, uncertainty and advancement

AP@10 uses known positives with denominator min(10,total known positives). Explicit-negative exposure counts only explicitly annotated negatives in the top ten. Report unjudged exposure separately. Worst-wording AP is the mean of each component's minimum over its six wordings. Cost is total pointwise judgments K, and two image presentations per judgment; cached replay is not measured latency, compute, or new neural inference.

Compute paired component bootstrap intervals using 10,000 draws, Python random.Random(58620261123), sampling 36 components with replacement per draw and linear 2.5/97.5 percentiles. Sort component IDs; generate each index vector with [rng.randrange(n) for _ in range(n)] and reuse the vectors across policies and metrics. Keep component-wise vectors intact. Intervals are nominal descriptive intervals conditional on fixed OOF predictions. Overlapping training sets, previous development use, hyperparameter/model-family choices and annotation uncertainty are not captured; do not call the quality margin formal noninferiority.

All six feasibility conditions must pass: mean K≤40; mean AP difference versus Original50 has interval lower bound strictly greater than −0.01; minimum-wording AP point is at least Original50−0.01; explicit-negative exposure point is at most Original50+0.005; at least two distinct depths are used; AP difference versus the matched-cost blind allocation has interval lower bound strictly above zero. The last condition asks whether routing adds information beyond merely changing the budget distribution.

Only after this cached feasibility gate passes should actual GPU end-to-end timing be separately frozen and measured. Otherwise retain the negative result, preserve all old methods and report why the controller was not advanced. No efficiency gain can be claimed from image/check counts alone.

All feasibility comparisons use a numerical tolerance of 1e-12: non-strict lower guards allow that slack, upper guards allow that slack, and strict interval-lower guards require exceeding the stated boundary by 1e-12. Utility ties use the same tolerance. Hyperparameter tie selection uses the exact lexicographic tuple stated above.

## Integrity and deliverables

Use separate files; preserve every historical protocol-bound source, cache, report and presentation. Freeze this plan, machine plan, new feature/router/evaluator/independent-auditor sources, tests, prepared inputs, static controls and source checksums before the first adaptive fit. An independently implemented audit reconstructs source alignment, feature boundary, grouped splits, training-only scaling, all inner selections, models/actions, metrics, blind control, bootstrap intervals and the gate. Tests should cover meaningful leakage and failure conditions. Produce an explained result with static frontier, OOF action histogram, limitations and reproducible commands. These are AI-assisted research references; course submission authorship remains the group's responsibility.
