# Frozen GCA development analysis specification

Written before collecting the additional 204 inputs. This is a **development advancement diagnostic**, not a confirmation test, untouched validation, or formal relevance-risk guarantee. The GCA controller, prompt, model checkpoint, pixel policy, groups, two orders and zero minimum margin remain unchanged from the separately frozen 12-input probe. All 216 inputs were available during architecture development; the 12 pilot outcomes have already been observed.

## Inputs and provenance

Analyze all 216 development inputs: 36 components, 36 intent families and six wordings per family. In this release components, reference groups and families map one-to-one; assert this relationship rather than assume it. Reuse the exact 72 existing probe records for its 12 inputs. Collect 1,224 new contexts on the remaining 204 inputs in four shards of 51 inputs/306 contexts. The merged cache contains exactly 1,296 observations. Preserve every source run fingerprint and record; origin metadata must identify reuse and each new shard honestly. No synthetic score or missing-observation imputation is allowed.

Source checks cover all plans, original instructions, reference/candidate bytes, expected keys, physical orders, ten actual answer-label logits/log probabilities/full-vocabulary normalizer, allowed-label mass, unrestricted greedy support, image grids, token counts, model profile, complete journals and runtime ledgers. Require every input and all six contexts before analysis. Failed attempts and resumes require complete accounting; they cannot disappear from the ledger. No supplemental or old held-out inputs enter this analysis.

## Prespecified methods

- **gca:** unchanged controller. Average the two ten-label conditional distributions by actual candidate identity; require both actual format guards; admit a unique pooled challenger at margin at least zero; exact disjoint swaps at baseline slots 1, 5 and 10. U is pooled, not a single-order veto.
- **original20:** original-instruction pointwise ordering of the first 20 retrieved candidates.
- **original44/original50:** global pointwise ordering of the corresponding real cached candidate pool; pointwise ties use earlier retrieval rank.
- **same_slot_pointwise44:** original20 baseline and the same exact groups/slots as GCA. Pick the highest real pointwise score among the incumbent and its eight challengers, keep the incumbent on a score tie, then earlier retrieval rank among challengers. Apply disjoint exact swaps.
- **rank_fusion:** equal-weight Borda on the same top44. Sum each candidate's initial retrieval rank (1–44) and descending original pointwise-score rank (1–44; pointwise ties use earlier retrieval). Sort ascending summed rank; summed-rank ties use earlier retrieval. No weights, constants or settings are fitted.
- **agreement_required:** the same actual two-order GCA observations and format guards. Require a unique hard winner in each order and the same canonical candidate identity in both. Only a challenger can replace its incumbent. U/incumbent/tie/disagreement retains. This is a descriptive controller ablation, not another neural inference run.
- **forward_only/reverse_only:** use only the corresponding actual context per group and its format guard. A unique hard challenger winner swaps; incumbent/U/tie retains. These are cheaper descriptive diagnostics, not alternatives selected using their outcomes.

The primary GCA ranking remains the unchanged zero-margin pooled rule regardless of ablation outcomes. Public unjudged images are not training negatives or certified irrelevant images.

## Metrics and cohorts

For every method retain every query and calculate known-positive AP@10 using the public denominator `min(10, number of annotated positives)`, explicit-negative exposure@10, and unjudged exposure@10. Mean AP is the average of family means. Observed worst-wording AP is the average of each family's minimum over all six wordings. Exposure metrics average the six wordings, then components/families. Since each family has exactly six inputs and one component, these means agree with input-weighted means.

The primary descriptive cohort is **all216**, 36 complete components/families. The prespecified sensitivity is **exclude_pilot204**, which removes the 12 reused pilot inputs and retains 34 complete components/families. The latter excludes direct probe reuse but remains development data, not untouched validation.

Report GCA minus every control/ablation for mean AP, worst-wording AP, explicit negatives and unjudged exposure. All differences are in unit fractions in JSON and may be shown as percentage points in prose. Known-positive gains/losses and per-group isolated swap utilities are retrospective diagnostics; multiple swap effects need not add. Report canonical order disagreement, admissions by slot, format support/failures, U/incumbent outcomes and all-unchanged inputs separately.

## Joint paired bootstrap

Use 10,000 replicates. Order units lexicographically by **component_id**. For all216 initialize Python standard-library `random.Random(58620261123)`; for exclude_pilot204 initialize `random.Random(58620261124)`. For each replicate draw exactly G indices with replacement using a nested replicate-by-unit loop and `rng.randrange(G)`, where G is 36 or 34. Use the **same draw-index matrix for every method, contrast and metric within that cohort**. Every sampled component retains all six wordings. For worst-wording AP calculate each component's observed minimum first, then bootstrap its mean.

Nominal paired 95% intervals are percentile quantiles at .025 and .975 with linear interpolation at `(N-1)*p` in the sorted replicate estimates. These exploratory development intervals are not corrected for multiple contrasts, do not repair previous outcome access, and do not certify generalization or safety.

## Conjunctive development advancement gate

Advancement of unchanged GCA to new external validation requires **every** condition below:

1. On all216, GCA minus Original50 mean AP point estimate is at least **0.01** (one percentage point).
2. The corresponding nominal paired 95% mean-AP lower bound is **strictly greater than zero**.
3. GCA mean AP is strictly greater than each of Original44, same_slot_pointwise44 and rank_fusion.
4. GCA observed worst-wording AP is at least Original20's.
5. GCA explicit-negative exposure point estimate is no greater than **both** Original20's and Original50's.
6. On exclude_pilot204, GCA minus Original50 mean AP is strictly greater than zero.
7. On exclude_pilot204, GCA explicit-negative exposure is no greater than Original20's.

These are practical progression choices fixed before the new observations, not statistical noninferiority margins or formal safety guarantees. If any check fails, do not start new external validation of unchanged GCA or select the best descriptive ablation as a replacement. Preserve the failure and use the findings to decide separate future work.

The authoritative machine-readable plan is `results/gca_development/analysis_plan.json`, with the root study plan in `research/gca_development_plan.md`. Gate comparisons use numerical tolerance **1e-12**: nonstrict comparisons allow this tolerance, and strict positive advantages/CI lower bounds must exceed it. This prevents floating equality from being reported as a strict gain; it is negligible compared with the one-percentage-point criterion.

## Cost and output contract

The full216 logical GCA method uses 4,320 reused actual original20 scores plus 1,296 setwise contexts: **5,616 ranking prompts and 21,600 image presentations**. Physical new collection is **1,224 prompts/12,240 image presentations**; the prior probe contributes 72 prompts/720 presentations. Keep reused versus new versus total actual support/token/runtime accounts separate. Cached pointwise time and end-to-end deployment latency are not measured by the new setwise runs.

Per input: GCA/agreement use26 ranking prompts/100 image presentations; single-order diagnostics use23/70; original20 uses20/40; original44/same-slot44/rank-fusion use44/88; original50 uses50/100. These counts are not FLOP or latency equivalences.

Write `results/gca_development/analysis_summary.json`, `controller_results.jsonl`, `per_query_policy_metrics.csv`, `per_family_policy_metrics.csv`, `group_decisions.csv` and `research/gca_development_results.md`. Summary keys include `summaries.{all216,exclude_pilot204}.{policy}`, `contrasts.{cohort}.gca_minus_{policy}.{metric}`, the complete advancement gate checks, provenance and split costs. The separate independent auditor reconstructs actual choices, rankings, metrics, bootstrap intervals and the gate without importing controller/analyzer code.
