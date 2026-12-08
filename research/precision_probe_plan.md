# Paired answer-head precision probe

Group 12 · 23 November 2026 · Development instrumentation pilot

## Motivation and scope

The completed raw-logit diagnosis found interior support ties at sorted positions10/11 for76/216 development inputs and44/96 already observed supplemental inputs. Each tied support has an identical saved True-minus-False margin, and answer logits lie on the BF16 grid. Existing code already casts returned logits to float32 before normalization. No cached arithmetic change can reconstruct the missing distinctions.

Test whether output-head arithmetic changes score resolution and rankings. This is not a claim that BF16 is a model bug or that finer scores are semantically better. The neural model, weights, upstream dtype, prompt, images and candidate pool remain fixed. The current public labels, candidates and old outcomes are previously observed development information. This local freeze precedes the new paired readouts; it does not create untouched confirmation.

## Outcome-independent sample

Use the first six development reference components after sorting by SHA256('precision-probe-components-v1:' + component_id), breaking hash ties by component ID. Retain all six native wordings of each selected component:36queries. Score the first50 original LinCIR candidates for each input:1,800new pointwise forward evaluations and3,600image presentations. Four physical shards contain nine complete queries each. Physical sharding does not change the whole-component analysis unit.

Selection uses no AP, labels, tie frequencies or generated outputs. Every input and failure is retained in reporting. Query-only projections for subsequent semantic-program preparation exclude gallery candidates, public relevance labels and all scores.

## Paired computation

Use the frozen Qwen2.5-VL-7B-Instruct revision cc594898137f460bfe9f0759e9844b3ce807cfb5, BF16, SDPA, seed586, batch1, pixels200704–401408, original pointwise system/user prompts and answer-token IDs. Recheck the checkpoint bytes against existing pins once before collection. Verify source/image hashes before model load. TF32 stays disabled and model.eval()/inference_mode are required.

For the very same final answer-token hidden state, record exactly three readouts:

1. full_bf16: the original full-vocabulary BF16 output head, retaining actual True/False logits and formatting metadata.
2. two_row_bf16: BF16 linear products using only those two output-weight rows.
3. two_row_fp32: the same two rows and captured hidden state cast to float32, with autocast disabled and TF32 disabled.

The latter pair separates dtype effects while holding matrix shape fixed. Comparing full and selected-row BF16 readouts measures shape/kernel effects. No dropout, weight update, new visual encoding or second VLM pass is introduced between readouts. Hook installation is temporary and removed even on failure. Assert exact dimensions, original BF16 dtypes, unchanged model parameters and no answer-head bias. Do not describe these as3×1,800neural judgments: the added readouts are arithmetic on one shared forward per candidate.

Save the captured final BF16 vector bytes and their SHA per judgment, plus the selected weight-row bytes once per worker. This adds a small auditable activation record; it is not a full-network activation dump. An independent CPU check can decode the vectors and compare dot products with high-precision reference arithmetic, allowing declared floating-point error. CPU arithmetic is not a bit-exact reproduction of a GPU kernel.

Before outputs, fix the independent arithmetic check: decode BF16 bit patterns, verify selected weight rows byte-for-byte against the pinned safetensors checkpoint, and compute float64 dot products. Require each selected FP32 logit within2e-5*max(1,absolute reference logit). Allow each BF16 readout one BF16 step at that magnitude plus the same small floating-point tolerance. Report maximum residuals; these bounds audit the computation, not score correctness. All ranking/metric/gate reconstruction uses the actually recorded GPU values without substituting the CPU reference.

## Analysis fixed before collection

Strictly join every judgment to its frozen query/candidate/rank/image profile. Require all1,800unique judgments, four complete shards, matching weights/labels/protocol hashes and finite logits. Preserve failures and partial records; do not silently impute missing scores. Calculate each raw margin True−False and a stable sigmoid support.

Globally rank by raw margin, with exact ties resolved by initial retrieval order, for each readout atK20 andK50. Check/report whether probability ranking differs through saturation; the margin profile is declared here and is not silently substituted into historical methods. Compare all policies within this fresh paired run. Differences from historical cached BF16 scores are context only and cannot be attributed to the head precision change.

Primary technical outcomes atK50 are total exact tied candidate pairs, exact10/11boundary ties, unique margin/support levels, changed full rankings and changed top ten. SecondaryK20 uses the same metrics. Quality uses AP@10, mean component minimum-wording AP, explicitly annotated negative exposure and unjudged exposure. Unknown gallery items are not confirmed negatives. Retain per-query and per-component differences and all three readouts. With only six components, report point estimates and component values; do not use pilot significance intervals or claim population superiority/equivalence.

## Fixed eligibility decision

All conditions are required to make FP32 eligible for a larger separately specified precision study:

- AtK50, two_row_fp32 has fewer total exact tied candidate pairs than two_row_bf16.
- At least oneK50full ranking differs between those selected-row policies.
- For bothK20 andK50, FP32 mean AP and observed component-minimum AP are each at least the fresh full_bf16 value, allowing1e-12 numerical slack.
- For bothK20 andK50, FP32 explicit-negative exposure is no higher than fresh full_bf16, allowing1e-12 slack.

This is a technical/point-quality development screen, not proof of accuracy gain, calibration, safety, generalization or efficiency. No threshold fitting, best-readout promotion or exclusion of failed cases. If it fails, preserve the numerical finding without scaling it as a quality method. The separate semantic change/keep hypothesis can still proceed using the frozen original arithmetic.

## Integrity, cost and next milestone

Freeze the plan, machine analysis specification, selector, scorer, collector, analyzer, independent auditor, tests, prepared inputs/image pins and new checkpoint-verification record before new readouts. Preserve all earlier protocols, source files, caches, test logs, reports and presentations. Keep append-only fresh output journals and actual runtime/image/token accounting. One four-GPU allocation is sufficient; avoid duplicated submissions and count allocation wall separately from summed worker/GPU-forward intervals.

After strict analysis and independent reconstruction, document the actual outcome and prepare the fixed20change/keep semantic pilot from source-only programs. Program authoring/review by AI is not independent human semantic certification and has no measured Qwen planning cost. No claim of saved generation time or deployment efficiency follows from manually authored programs. Full claims require a later frozen evaluation on genuinely new reference components.
