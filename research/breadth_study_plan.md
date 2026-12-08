# Candidate breadth versus repeated wording checks

Planning date: 22 November 2026. This is a new, exploratory development study. It does not revise the completed held-out disagreement experiment or reuse that cohort as fresh validation.

## Why this study is justified

The completed disagreement method used 50 candidate–wording judgments to inspect 20 distinct images. Its full held-out success criterion was not met, and it did not establish a benefit over original-only20. The next question is whether the same 50-judgment budget is better spent on 50 distinct images, each checked once with the incoming instruction.

The development coverage audit reproduces all 216 stored top-20 orders exactly. Expanding to50 increases known-positive hit rate from75.926% to89.815%, recall from32.363% to51.552%, and ideal mean AP@10 ceiling from36.866% to56.745%. Thirty previously empty shortlists obtain a known positive. These label-based ceilings justify inference but do not predict actual ranking gains: new candidates can also introduce false positives.

## Fixed method and comparisons

The sole primary breadth method is **original50**: frozen LinCIR's first50 distinct candidates, reference excluded, ranked by the frozen Qwen verifier under the original incoming instruction only. The incoming instruction, image preparation, model revision, prompt, first-answer-token True/False scoring, BF16/SDPA inference, batch size2 and initial-retrieval-rank tie breaking match the completed development experiment. There is no new training, rewrite generation, or text-review panel.

Reuse the existing 20 original-wording scores exactly. Collect only ranks21–50: 216inputs ×30new judgments =6,480 new physical judgments. Original50 consumes50 logical judgments per input; cached reuse reduces the incremental research collection cost, not its deployment budget. Old original-only scores are not rerun or edited. Numerical variation remains possible for independently collected new candidates and is not captured by the bootstrap.

Primary comparison: original50 minus original20. Secondary matched-budget comparison: original50 minus disagreement50. Retrieval20 and retrieval50 are context controls; their top-ten lists must coincide because the first20 candidates are preserved. Top100 is a coverage diagnostic only, not a scored alternative. We will not choose a best candidate count after looking at outcomes.

## Advancement gate, fixed before new scoring

Advance original50 to a fresh supplemental evaluation only if all three conditions hold on development:

1. Mean AP@10 point improvement over original20 is at least0.01 AP units (**one percentage point**).
2. Worst-wording AP@10 point difference is nonnegative.
3. The nominal paired95% component-bootstrap interval for mean AP improvement has a strictly positive lower bound.

Use2,000 bootstrap replicates, seed586, whole reference components, all six incoming wordings, and equal family weighting. Report the worst-wording interval regardless of outcome. Its point-estimate gate does not prove no harm or formal noninferiority. Secondary contrasts have no role in this conjunction and are not multiplicity-adjusted.

The study reuses a development cohort already inspected; it is exploratory even though the new scoring/decision procedure is locally frozen. Intervals condition on the selected cohort, public labels and realized score cache, omitting label and numerical-run uncertainty.

## Diagnostics and direction decision

Report all intended inputs, including zero-positive pools. Preserve public relevance denominators and report explicit-negative and unjudged fractions separately. Count inputs helped/harmed/unchanged; identify which newly retrieved known positives reach the top ten; separately count new explicit negatives and unjudged entrants. Analyze failure examples without using labels in any deployed selector.

If the gate fails, do not relabel the broader pool as an improvement. Use coverage versus realized ordering and the promotion diagnostics to decide whether retrieval-preserving ranking or candidate verification reliability is the next problem. Any revised scoring or fusion rule must be a new development study rather than a retrospectively successful version of this protocol.

If the gate passes, reserve a new component-disjoint PinPoint cohort whose new-method outputs have not been examined. A supplemental one-input-per-component AP study can validate breadth ranking, but cannot reproduce the six-wording robustness endpoint or establish cross-dataset generalization. Selection must use metadata criteria and a deterministic hash before its retrieval/verification outcomes are accessed. The old165families and all their linked reference components remain excluded.

## Reproducibility

`results/breadth_development/protocol.json` and its digest bind the inputs, old caches, inference wrapper, metric implementation, executable analyzer and this plan before collection. The new verifier imports the unchanged actual-checkpoint scorer. New per-judgment logs preserve both answer logits and exact input identities. A strict merge must recover all6,480 unique intended judgments before any performance table is produced. Original frozen artifacts remain read-only.
