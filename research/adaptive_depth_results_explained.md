# Adaptive verification depth: architecture and actual results

Group 12 · 23 November 2026 · AI-assisted research and learning reference

This companion explains the implemented controller, the experiment and what its result allows us to claim. The earlier project guide explains composed image retrieval from the beginning; this report continues it after the failed fixed-slot GCA study.

## 1. What we implemented and what happened

The controller is implemented and evaluated. On 216 development inputs from 36 reference-image components, it uses **46.389 candidate judgments per input** and obtains **24.039% mean AP@10**, versus 24.394% for fixed50 and 20.954% for fixed20. The frozen six-part feasibility rule **FAILS**. This is grouped development evidence; the data and public labels were already observed during project design.

The logical-check reduction relative to fixed50 is 7.22%. These are cached-score replays with zero new neural judgments. They do not measure GPU time, total compute, energy or deployment latency. The controller does not meet the advancement rule, so a new GPU timing collection was not launched.

## 2. The task and the two-stage architecture

Composed image retrieval takes a reference image and an instruction such as 'same jacket, but blue' and searches an existing gallery. LinCIR supplies an initial ranked candidate list. The vision-language verifier Qwen inspects the reference, instruction and one candidate and assigns conditional True/False support. This support is a ranking score; a value of 0.8 is not a certified 80% probability of correctness.

![Two-stage adaptive architecture](../results/adaptive_depth/adaptive_depth_architecture.png)

First retrieve fifty candidates and score the first twenty with the original instruction. Compute twelve signals from those twenty scores and the inexpensive retrieval similarities. The fitted controller chooses a total depth of 20, 30, 40 or 50. If it chooses thirty, score only the next ten candidates. Then sort all thirty scores globally. A late candidate can become rank one. The original twenty positions are not protected.

The neural retrieval/verifier weights and pointwise prompt stay frozen. We train only a small statistical ridge controller on training components. Its online API receives no relevance labels or verifier scores for unscored candidates. The callable scorer runs first20 before the decision and exactly the chosen remaining prefix afterward. Synthetic tests check this execution boundary; no live GPU timing claim follows from the wrapper.

## 3. The important terms and early signals

A **candidate** is a gallery image. A **depth K** is the number of candidates verified for one input. A **pointwise judgment** checks one candidate at a time. A **global ranking** sorts every scored candidate together. An **explicit negative** is an image the dataset explicitly marks incorrect. An **unjudged image** has no public positive or negative annotation; it is not a confirmed negative.

| Signal group | What the controller can observe | Why it might help |
|---|---|---|
| Initial support | Maximum, mean, population standard deviation and fraction at least 0.5 among first20 | Whether the initial pool looks uniformly weak or contains strong matches |
| Score uncertainty | Mean binary entropy of first20 support, in natural-log units | Whether support concentrates near 0.5; this is not calibrated correctness uncertainty |
| Top-ten boundary | Tenth score; tenth-minus-eleventh gap; first-minus-second gap after sorting first20 | How stable the current ranking may be |
| Retrieval tail | Similarity gaps 20−21, 20−50 and 1−20 | Whether later candidates remain close to the initial pool |
| Ordering agreement | Rank correlation between retrieval and first20 verifier order | Whether the two ranking signals disagree |

These are twelve fixed numerical features. We do not select features after examining the adaptive result. No candidate IDs, input text, other native wordings or late verifier scores are predictors. The feature preparation and separate auditor reconstruct them directly from the historical caches.

**AP@10** rewards known positives appearing early in the returned top ten. For example, positives at positions 1 and 3 contribute (1 + 2/3), divided by min(10,total known positives). Images without known-positive labels receive no AP credit, which makes incomplete public annotations a limitation. **Worst-wording AP** first takes the minimum AP among six native wordings in each component, then averages those minima. It describes this observed set of wordings, not every possible paraphrase.

## 4. How training and testing avoid component leakage

The controller predicts the AP gain from thirty, forty or fifty scores relative to twenty. Ridge regression fits linear predictors while penalizing large coefficients; the alpha setting controls the penalty. A price subtracts a fixed cost from predicted gains for extra candidates. Choose the depth with highest predicted gain minus price*(K−20)/30, breaking numerical ties toward smaller K. Neither the predicted gain nor the price-adjusted utility is a probability.

**Nested cross-validation** uses two levels. Six outer folds each hold out six complete reference components. Within the other thirty components, five inner folds select among four alpha values and five prices. Every scaler and regression is fit using training rows only. All six wordings stay together at both levels. Each input's headline action is therefore produced by a model that did not train on that component. These are **out-of-fold (OOF)** predictions.

Inner selection chooses the cheapest setting whose AP and observed worst-wording AP are at least fixed50 minus one percentage point and whose explicit-negative exposure is no more than half a point higher. If none qualifies, it uses fixed50. The static comparator selects the cheapest single fixed depth meeting the same guards. The outer evaluation used the fixed50 fallback in 0/6 folds. The same rule, search grid, grouping and fallback were frozen before adaptive fitting; they were not changed to improve this result.

The **matched-cost blind control** removes the link between an input's features and its chosen depth. Within each outer test fold, it averages all assignments of observed six-wording depth vectors to recipient components. It has the same expected budget and depth frequencies. If the router cannot beat it, merely choosing a mixture of depths is insufficient evidence that its signals identify useful expansion. Minimum-wording AP is computed for each complete assigned vector before averaging.

## 5. Actual development results

| Policy | Mean depth | Mean AP@10 | Worst-wording AP | Explicit negatives@10 |
|---|---|---|---|---|
| Fixed20 | 20.000 | 20.954% | 9.977% | 9.954% |
| Fixed30 | 30.000 | 22.384% | 11.319% | 8.287% |
| Fixed40 | 40.000 | 23.709% | 11.187% | 7.778% |
| Fixed50 | 50.000 | 24.394% | 12.901% | 7.315% |
| Inner-selected static | 48.333 | 24.086% | 12.007% | 7.361% |
| Blind, matched cost | 46.389 | 23.945% | 11.622% | 7.454% |
| Adaptive OOF | 46.389 | 24.039% | 11.759% | 7.407% |

![Quality-cost comparison and selected depths](../results/adaptive_depth/adaptive_depth_results.png)

The figure shows point estimates; it is not fresh validation. All fixed-depth rankings use the same real cached original-wording scores. The blind point is an expected randomized allocation, not a deterministic fractional-depth action.

| Adaptive contrast | Mean AP difference, nominal 95% interval |
|---|---|
| Versus fixed20 | +3.085 pp [+0.902, +5.558] |
| Versus fixed50 | -0.355 pp [-1.290, +0.342] |
| Versus inner-selected static | -0.047 pp [-0.528, +0.405] |
| Versus blind allocation | +0.094 pp [-0.166, +0.358] |

Here pp means percentage points, not a relative percentage change. The nominal intervals resample 36 whole reference components 10,000 times, retaining all six wordings. They condition on fitted OOF predictions and do not repeat model selection. Overlapping training sets, prior use of development outcomes, annotation errors and the choice of model family are not captured. The one-point quality guard is not a formal population noninferiority conclusion.

| Frozen feasibility condition | Result |
|---|---|
| Mean depth at most 40 | FAIL |
| AP interval lower bound versus fixed50 above −1 pp | FAIL |
| Worst-wording AP point at least fixed50−1 pp | FAIL |
| Negative exposure point at most fixed50+0.5 pp | PASS |
| At least two different chosen depths | PASS |
| AP interval lower bound versus blind allocation above zero | FAIL |

The unavailable-label oracle reaches 27.289% mean AP at mean depth 28.519. It chooses using the answer labels for each input and has no equal-budget guarantee. It demonstrates possible action variation, not that a usable router can predict it. It is excluded from the achieved-method plot and advancement rule.

## 6. The already observed 96-input supplement

The final research artifact selects mode **ridge**, alpha **0.1**, price **0.01** using development-only grouped selection, then fits on all development components. The supplement's outcomes never choose these settings. However, these 96 same-benchmark components were already observed in the previous breadth study, so this is a retrospective transfer diagnostic, not new prospective confirmation. Each component has one wording; no six-wording robustness claim is possible.

| Policy | Mean depth | Mean AP@10 | Explicit negatives@10 |
|---|---|---|---|
| Fixed20 | 20.000 | 27.875% | 7.604% |
| Fixed30 | 30.000 | 27.932% | 6.146% |
| Fixed40 | 40.000 | 27.153% | 6.146% |
| Fixed50 | 50.000 | 27.340% | 6.146% |
| Final controller | 41.146 | 26.978% | 6.250% |

No supplemental threshold fitting or best-result promotion was performed. Its descriptive result cannot override the development feasibility decision.

## 7. What the result changes

The tested controller does not clear the development screen. Keep the economical fixed20 baseline and retain fixed50 as a development quality reference only. Do not claim that this architecture establishes an efficiency gain, and do not rescue it by selecting a favorable outer-test setting. The useful result is a concrete executable test and a measured limit on these early signals under this design.

The OOF gain-prediction diagnostics compare the selected ridge models with a predictor that always outputs their outer training set's average expansion gain. The reported score below is 1−(ridge squared prediction error / constant-predictor squared error). A negative value means slightly worse prediction than that constant. These diagnostics were included before fitting and do not select a replacement model.

| Expansion target | Relative gain-prediction score |
|---|---|
| AP(30)−AP(20) | -0.00341 |
| AP(40)−AP(20) | -0.00958 |
| AP(50)−AP(20) | -0.00903 |

Under this linear model, the twelve signals do not reduce squared prediction error below the training-average baseline. Together with the inconclusive same-cost blind comparison, this gives little support for query-specific expansion decisions under this design. It does not prove that no nonlinear predictor could work.

This does not rule out every adaptive controller. A later version must change a specific justified assumption, record a new protocol, and validate on genuinely new reference components. More complicated learned routing is not supported simply by the unavailable-label oracle. Further experiments should be motivated by component-wise prediction errors and incomplete-label limitations, rather than a search for a favorable aggregate result.

The earlier GCA fixed-slot result is unchanged. This method chooses how many candidates to score and permits global sorting; it does not choose three fixed-slot replacements. Both address allocating verification effort. This study does not claim a new state-of-the-art algorithm or novelty merely from combining ridge regression and adaptive depth. The earlier [literature and architecture report](aca_research_and_architecture.md) preserves the reviewed 2025–2026 research and its limits.

## 8. Files, verification and reproduction

The independent implementation audits raw-score alignment, all twelve features, grouped folds, training-only scaling, all inner choices, fitted models, OOF actions, global rankings, public-label metrics, the blind control, bootstrap draws and the six-part decision. Passing the audit verifies implementation and arithmetic; it does not turn development evidence into scientific confirmation.

All 222 historical and new tests passed before adaptive fitting. A separate integration check executes the online wrapper on all 216 saved outer-fold controllers and all 96 final-controller inputs using real cached-score callbacks. The requested candidate lists, early features, chosen depths, returned scores and global rankings match exactly. This verifies the two-stage execution path on 312 inputs; it is a cached callback simulation, not live neural inference or latency measurement.

The model artifact is final_model.json. The online function verify_adaptive_depth in src/adaptive_depth_pipeline.py loads it with load_depth_controller, scores first20 through a caller-supplied pointwise scorer, chooses K, and scores the additional prefix. It never accepts a complete fifty-score cache as an inference argument. The evaluation uses cached scores to avoid spending more GPU time testing an unproven routing hypothesis.

Run these commands from the project folder with the project Python environment. Preparation is idempotent and checks raw source hashes. The frozen protocol prevents silent source edits before reconstruction.

```bash
.venv311/bin/python scripts/prepare_adaptive_depth.py
.venv311/bin/python scripts/freeze_adaptive_depth.py
.venv311/bin/python scripts/evaluate_adaptive_depth.py
.venv311/bin/python scripts/audit_adaptive_depth.py
.venv311/bin/python scripts/validate_adaptive_depth_pipeline.py
.venv311/bin/python scripts/build_adaptive_depth_report.py
.venv311/bin/python scripts/validate_adaptive_depth_deliverables.py
```

Evidence is under results/adaptive_depth. The frozen human plan is research/adaptive_depth_plan.md and the authoritative machine plan is analysis_plan.json. All historical frozen sources, caches, reports and presentation files are preserved. No new GPU collection, benchmark submission, external message or publication was performed by this cached study. The course's group-authored submission requirements still apply; this document and code are AI-assisted research references.
