# Supplemental candidate-breadth AP evaluation plan

22 November 2026. Execute only if the separately frozen development advancement gate passes. This plan is written before supplemental LinCIR/Qwen query outputs are accessed. It is locally frozen, not externally preregistered.

## Cohort and scope

Use the fixed96-query manifest in `results/breadth_fresh/selection/manifest.jsonl`, one deterministically selected input from each of96reference components. Every component is disjoint from all components used by the old165-family development/held-out study. Selection uses only predefined metadata screens, historical canonical-label stability, unchanged-reference components and a fixed hash rule. The selection record preserves all333eligible supplemental rows, the chosen IDs and source fingerprints.

These are public PinPoint inputs from incomplete wording families, not a new external benchmark. Public metadata and released-baseline audits previously covered the release globally; only these new-method query outputs remain unobserved. Historical stability is not semantic certification. All required reference/positive/negative images are available in the same109,598-image gallery.

## Method, comparator and endpoint

Frozen official LinCIR/CLIP retrieves50unique candidates per incoming instruction, excluding its reference. The same frozen Qwen checkpoint/prompt/numerical profile as the main study gives each candidate one original-instruction score. No rewrites or review are used. Rank by score with initial retrieval rank as a deterministic tie-breaker.

**Original50** uses all50scores. **Original20** uses the first20candidates' scores from the same cache. Both therefore share exactly the same scores on common candidates. Retrieve20 is a descriptive starting-point control. Collect96×50=4,800actual judgments in four24-query shards; all96intended queries remain in the denominator, including any zero-positive shortlists.

The primary endpoint is mean AP@10 difference, original50 minus original20, with a paired95% component percentile-bootstrap interval,2,000replicates,seed586. Each component contributes one query. Preserve all distinct known-positive labels in AP denominators; do not treat unjudged images as proven negatives. Report explicit-negative and unjudged fractions, shortlist hit/recall/ceiling, counts of inputs helped/harmed/unchanged, and the whole primary interval.

The fixed **supplemental support criterion** requires BOTH a mean AP point improvement of at least0.01(**one percentage point**) AND a strictly positive nominal95% lower bound. Report failure or uncertainty if either condition is absent. This is a single specified mean comparison, not selection among candidate counts or prompts. Top100 is not scored. No new weighting, calibration or fusion is tuned on supplemental outcomes.

There is only one incoming wording per component. Do not report its minimum AP as “worst-wording robustness,” because that would be the same AP renamed. This supplement cannot validate the original six-wording hypothesis, human relevance accuracy, or cross-dataset generalization. Intervals condition on the cohort, public labels and realized scores and omit annotation and numerical-rerun uncertainty.

## Frozen stages and audit

The parent `results/breadth_fresh/protocol.json` binds this plan, selection, query retriever, analyzer, scorer, merger and old source identities before fresh retrieval. After retrieval, a separate `scoring_protocol.json` binds that unchanged parent and the realized candidate manifest, query provenance and four scoring shards before verifier collection. This second binding fixes candidate identities; it cannot change the parent method, endpoint or support criterion.

The shared collector's internal execution mode is named `fresh_external`. This is a software compatibility tag, not a claim that the dataset is external. Prepared rows must retain the actual cohort label `fresh_supplemental_ap_validation` separately, and all human-facing reports use “same-release, component-disjoint supplemental AP evaluation.”

Require every journal key, both answer logits, valid token IDs, profile, input hash and exact4,800-judgment coverage before computing the endpoint. The query-only retriever must pass an exact old-development embedding/top20 compatibility check and reuse the original gallery embeddings read-only. Its compatibility query is excluded from the supplemental outputs.

If the support criterion passes, the defensible direction is broader original-only verification under this setup, with future work on cost/quality tradeoffs and broader benchmarks. If it fails, preserve that result and do not search the supplement for a favorable candidate count or revised rule.
