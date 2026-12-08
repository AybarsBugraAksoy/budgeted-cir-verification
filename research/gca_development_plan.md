# Fixed-setting GCA development study

Design date: 23 November 2026. This plan is to be hashed with implementation and inputs before collecting the remaining GCA development outcomes. It follows the already observed twelve-input pilot. It is a local development protocol, not external preregistration or an independent confirmation study.

## Question and scope

Does the unchanged Grouped Comparative Admission (GCA) prototype justify a new external validation study, compared with ordinary verification and simpler admission rules? The pilot's mean AP gain came with more explicit-negative exposure. The larger study must measure both, without selecting a threshold or architecture after viewing its new outcomes.

Use the existing **36 development families, 36 reference-connected components and 216 inputs**, six incoming wordings per family. The pilot comprises two complete families / twelve inputs. Report all 216 as the main development panel, and the other **34 families / 204 inputs** as a required sensitivity panel. Excluding the pilot removes its directly observed GCA outputs; it does not undo the use of all 216 labels in capacity diagnosis or earlier pointwise development. Neither panel is untouched validation.

All 129 old held-out families and the 96-input supplement have already been observed. Do not use them to tune this study or claim they are fresh confirmation. No new external-benchmark outcome is part of this protocol.

## Method fixed before the remaining inference

Reuse the frozen `src/grouped_setwise_admission.py`, `src/gca_verifier.py`, `prompts/gca_setwise_v1.json` and original Qwen loader without editing them. Configuration is `gca-order-v1`, minimum allowed-label mass 0.90, minimum pooled margin 0.0 and no third order.

For each incoming wording, use its frozen LinCIR top 44, excluding the reference. Original20's actual original-wording scores sort the first twenty anchors, with earlier retrieval rank resolving ties. Three fixed groups use challengers 21–28, 29–36 and 37–44 and target original baseline slots 1, 5 and 10. Show the reference plus nine candidates in a stable hash permutation and its reversal, reference first in both. Read actual first-answer support for A–I and U. Average allowed-label conditional support by image identity, including U. Both actual format guards must pass: allowed-label mass and allowed unrestricted vocabulary argmax. A unique challenger with margin at least 0 can replace its exact original incumbent. Pooled U/incumbent/tie or valid low-format support retains it. Missing or malformed observations fail validation; they are not imputed as abstentions.

At most three exact swaps occur. There is no protected prefix, AP guarantee, calibrated relevance probability or formal risk bound. No generated rewrite, contract, rationale or synthetic image is added. The prompt treats requested changes and required retained properties jointly, including explicit negation, quantity, relations and allowed category/identity changes.

## Genuine collection, reuse and provenance

The full panel requires **1,296 ten-image contexts**, 216 × 3 groups × 2 orders. Reuse the existing **72** genuine pilot records unchanged, with their original provenance. Collect only the remaining **1,224 contexts** on 204 inputs. Four deterministic computational shards each contain 51 inputs / 306 contexts; they need not coincide with statistical components. Merged analysis always retains whole components and all six wordings.

Use separate new files and `results/gca_development/`. Do not overwrite any pilot, breadth or original study artifact. A merge-origin sidecar must bind every row to either its original pilot record or its new shard, preserving raw records rather than assigning them invented common provenance. Require exact planned keys, identities, prompt text, image bytes, actual ten-label logits/log probabilities, full-vocabulary normalization, unrestricted greedy support, tokenizer IDs, ten image grids, visual/input tokens and synchronized runtime. Preserve failed attempts and every real completed judgment. Resume may skip already valid observations; it must not select whichever duplicate score looks best.

Use the same pinned Qwen2.5-VL-7B checkpoint, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, BF16, SDPA, seed 586, batch 1, min/max pixels 200704/401408 and an 8,192 actual-input-token cap. Do not truncate oversized contexts or silently reduce resolution. The unchanged scorer checks each answer label at the actual assistant-answer boundary. Collector/input provenance fingerprints use UTF-8 JSON (`ensure_ascii=False`); controller context IDs keep their original default-ASCII convention. Test these separately.

## Prespecified controls and ablations

All controls use the same original instruction and appropriate cached real scores. No unasked comparative observation may be synthesized.

| Policy | Exact definition | Logical prompts / image presentations per input |
|---|---|---:|
| Original20 | Sort the first 20 candidates by original pointwise score; ties earlier retrieval |20 /40|
| Original44 | Sort the same 44 candidates by original pointwise score |44 /88|
| Original50 | Sort the first 50 by original pointwise score |50 /100|
| Same-slot pointwise44 | At each of GCA's three fixed slots/groups, choose the highest independent score among incumbent and its eight challengers; incumbent wins score ties, then earlier retrieval; exact swaps |44 /88|
| Equal rank fusion | On the same top 44, rank ascending by initial retrieval rank + original pointwise rank; pointwise ties and rank-sum ties use earlier retrieval. Both ranks are 1–44; no weights or constants fitted |44 /88|
| GCA | Unchanged two-order pooled-support controller |26 /100|
| Agreement required | Use the same two actual contexts. Admit only when both individually have the same unique canonical challenger argmax and both format guards pass. U/incumbent/argmax tie/disagreement retains |26 /100|
| Forward only | Use only the actual forward observation; admit its unique challenger argmax if its format guard passes; otherwise retain |23 /70|
| Reverse only | Identical rule with only the actual reverse observation |23 /70|

The single-order rules use genuine subsets of the collected observations. They do not duplicate one view to pretend a second observation exists. All replacement rules use the exact frozen groups, slots and incumbents, with no subsequent global sort. Agreement and single-order policies are prespecified ablations, not alternative main methods selected after outcomes.

Rank fusion is a deliberately simple fixed baseline, not a reproduction of G-MIXER or another published system. Cached pointwise collection cost is still counted logically. Reuse does not make any method free at deployment.

## Metrics, grouping and uncertainty

Calculate AP@10 against the existing public positives, using the frozen denominator `min(10, number of positives)`. Mean AP gives each family equal weight. Observed worst-wording AP is the mean of each family's minimum AP across its own six incoming wordings, calculated separately for each method. Do not take the minimum of paired differences instead.

Report explicit-negative exposure and unjudged exposure as fractions of the ten displayed positions, averaged with the same family weighting. Unjudged is not a certified negative. Also report acceptance/retention reasons, actual order disagreement, helpful/harmful/unchanged inputs, known positives gained/lost, explicit negatives added/removed, changes at each eligible rank and all-unchanged cases. Isolated swap AP utilities are retrospective and generally nonadditive; whole-ranking AP is the method outcome.

For each cohort, report paired contrasts of GCA minus every control for mean AP, worst-wording AP, explicit-negative exposure and unjudged exposure. Use **10,000 percentile bootstrap replicates over whole reference-connected components**, with all families and wordings retained and equal family weighting. Validate 36 components/families for all 216 and 34 for sensitivity 204. Components are sorted by ID. Within each cohort use one shared index matrix for every method and metric, generated with standard-library `random.Random(seed)` and exactly one `rng.randrange(G)` per draw in nested replicate×G loops. Seeds are 58620261123 for all 216 and 58620261124 for sensitivity 204. Percentile endpoints interpolate linearly at `(N−1)×p`, p=0.025/0.975.

These are nominal, conditional development intervals, not simultaneous intervals or guarantees after method selection. They omit annotation uncertainty, model numerical reruns and architecture-selection uncertainty. Do not bootstrap 216 individual wordings as if independent, or describe the sensitivity panel as new validation.

## Development advancement rule

Advance the **unchanged** GCA configuration to a separately frozen external validation study only if **all** conditions hold:

1. On all 216, its mean AP point gain over Original50 is at least **1 percentage point**.
2. The nominal paired 95% interval's lower endpoint for that mean contrast is strictly positive.
3. Its all 216 mean AP point estimate strictly exceeds each of Original44, same-slot pointwise44 and equal rank fusion.
4. Its all 216 observed worst-wording AP point estimate is at least Original20's.
5. Its all 216 explicit-negative exposure point estimate is no greater than **both** Original20's and Original50's.
6. On sensitivity 204, its mean AP point estimate exceeds Original50's and its explicit-negative exposure is no greater than Original20's.

Numerical comparisons use tolerance 1e−12: non-strict point conditions allow that tolerance, while strictly positive advantages and the primary interval lower bound must exceed it.

The negative and worst-wording conditions are practical **point-estimate advancement guards**, not statistical noninferiority, safety or calibration certificates. The conjunction does not turn all reported intervals into simultaneous confidence intervals. Agreement/single-order ablations do not replace the main method in this decision. If the rule fails, report that failure and do not launch external validation of unchanged GCA merely because one subgroup or secondary metric looks favorable. A revised threshold, prompt, grouping or model is a new development version that needs its own specification and evidence.

## Cost accounting and independent verification

New physical collection is 1,224 prompts /12,240 image presentations, excluding the already executed pilot 72 /720. All 1,296 comparative observations together represent 12,960 image presentations. The full logical GCA ranking panel adds 4,320 reused pointwise judgments /8,640 image presentations, yielding **5,616 prompts /21,600 image presentations**, or 26 /100 per input.

Report newly executed GPU forward/preprocessing/model-load/process/allocation times, actual tokens, image grids, failures, resumes and peak memory separately from reused pilot costs and cached pointwise work. Four parallel allocations' elapsed times are not a single end-to-end query latency. Matching Original50's 100 image presentations does not establish equal compute, tokens, latency or memory; baseline deployment timing has not been measured in this study.

Require strict merge, main analysis and a separate independent reconstruction of identities, scores, swaps, metrics, bootstrap draws/quantiles, costs and advancement conditions. The independent implementation must not call the main controller or analyzer as its oracle. All frozen pilot/original sources and empirical/report artifacts remain unchanged. Publish actual findings and a reviewable result document only after these checks, retaining failures and documented validator corrections if any occur.
