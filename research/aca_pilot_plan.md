# ACA v1 development execution pilot

22 November 2026. This is an execution and measurement diagnostic for the proposed Anchored Comparative Admission architecture, not a confirmatory retrieval experiment or external preregistration.

## Fixed selection and method

Select two complete development families by SHA-256 ordering of `aca-smoke-v1:` plus intent ID. Preserve all six incoming wordings per family, including queries with no nominees. The fixed twelve-input selection is in `results/aca_smoke/selection.json`; no old held-out or supplemental query enters this pilot.

Reuse the existing thirty original-wording scores per input: twenty anchors plus retrieval ranks 21–30. The controller sorts anchors, protects the first three positions, and nominates at most three challengers with distinct original top-ten target slots. Proposal priority is descending raw challenger score with retrieval-rank ties. These scalar scores propose comparisons but do not authorize ranking changes.

The current immutable manifest contains 25 challenger/incumbent pairs and 100 comparative observations: two criteria × two candidate orders per pair. Two queries have zero nominees and remain in the analysis. No missing comparative observation may be substituted from independent pointwise scores.

Each new prompt sees the reference image, both candidate images and the full original instruction. The criteria are requested change and instruction-supported retained constraints. Labels A/B express a materially better satisfying candidate, E means both satisfy equally, N neither satisfies, and U unclear. Requested object/category changes are allowed; no universal identity or image-similarity condition is imposed.

For acceptance, candidate-identity-mapped decisions must agree across image order, neither criterion may favor the incumbent or yield N/U, and at least one criterion must strictly favor the challenger. The format-mass guard is 0.90; minimum logit margin is 0, with exact ties abstaining. These are untuned engineering defaults, not calibrated correctness probabilities.

Accepted pairs swap the challenger into its exact compared incumbent's original slot. The displaced incumbent moves to that challenger's old tail position. All other anchor positions stay fixed; complete abstention reproduces the original baseline top twenty. These are structural invariants, not AP guarantees.

## Actual and counterfactual costs

The pilot newly collects 100 three-image comparative prompts: 300 physical image presentations. Its 360 pointwise scores are reused from completed development caches. A deployed execution of these twelve inputs would consume 360 pointwise prompts plus 100 comparative prompts, or 460 prompts and 1,020 image presentations. The architecture's per-query cap remains 42 prompts /96 image presentations; unused nominee slots are not charged as executed work.

Report actual text/visual tokens, image grids, synchronized GPU-forward seconds, preprocessing, final-process wall time, peak memory and failures. Reusing cached pointwise scores does not make their deployment cost zero. Image-count matching does not establish equal FLOPs or latency.

## Prespecified engineering checks and readout

Before reporting a completed pilot, require exactly 100 intended unique records, all five full first-answer logits/log probabilities, actual answer-boundary token IDs, full-vocabulary normalization consistency, physical A/B image mapping, source/profile hashes, batch totals and complete controller evidence. Verify all twelve input identities and unchanged public labels against the original development sources. Keep raw answer-format mass; bounded floating-point clipping may occur only inside the controller after validation.

Report descriptive original20, original30 and ACA AP on all twelve inputs, equal-weight family means and observed six-wording minima, acceptance reasons and helpful/harmful changes under known-positive AP. With only two families, report no population confidence interval, robustness confirmation or accuracy-success declaration. Unit-fixture observations are not empirical model results. Unjudged promoted images are not proven false positives.

The executable controller, prompts, scorer, collector, analyzer, input manifest and source caches are hash-bound in a new protocol before comparative inference. Complete the real-cache audit before accessing AP summaries. Any future threshold fitting, router change or full evaluation remains development work and requires new untouched validation before a generalization claim.
