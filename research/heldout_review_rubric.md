# Frozen source-only rewrite review rubric — held-out evaluation

Version 1.0, 21 November 2026. These rules carry forward the conservative development-review procedure. They govern the upcoming locally frozen held-out experiment; they are not an external preregistration. The root protocol and its recorded hashes determine the final cohort and analysis settings. Expected panel: 129 intents, 774 incoming instructions, and 123 reference components; verify these against the frozen protocol before inference.

## Scope and interpretation

The experiment estimates allocation performance **conditional on a generated-and-AI-reviewed text panel**. A review pass is an AI source-language judgment, not independent human certification of equivalence, correctness of public relevance labels, or equivalence between all six native benchmark wordings. Development outcomes and project context are already known; reviewers must remain blind to new held-out model scores and policy outcomes.

Each generated rewrite is compared only with its own current original instruction, `t0`. Review does not repair `t0`, reinterpret the reference image, adjudicate candidate relevance, or choose easier cases. Poor or ambiguous native wording remains poor or ambiguous. The same review standard applies regardless of edit count, expected retrieval difficulty, or the prior development result.

## Information boundary

Reviewers may inspect only:

- Query ID, exact current `t0`, and its two frozen model-generated rewrite strings.
- Raw generation identity, source-instruction hash, source-generation file hash, and review provenance needed to bind a decision to the correct input.
- This rubric and prior development examples that establish the same review standard.

Use a projection containing only `query_id`, `t0`, and `rewrites` when displaying a batch. Do not inspect held-out images, candidate identities/ranks, relevance labels, retrieved scores, verifier probabilities/logits, disagreement/entropy priorities, error cases, or method summaries. Do not borrow a constraint from another native benchmark wording, even if it occurs in the same batch or family. Broader project context is disclosed; no stronger blinding claim is made.

Operational counts, file existence, completion markers and hashes may be checked without opening score contents. A coordinator may monitor collection health but must keep held-out policy analysis embargoed until review is closed and the complete intended cache passes validation.

## Fixed semantic checks

| Dimension | Preserve | Correct conservatively when a rewrite does this |
|---|---|---|
| Object and reference binding | Explicit `same`, `this`, `these`, depicted/image/reference binding, singular/plural, and the source object category | Replaces “the same chair” with “a chair,” infers “chair” from generic “item,” or changes “seat” into a narrower subtype |
| Requested operation | Add/remove/replace/retain, source-to-target direction, and target category | Changes conversion into a target to mere suitability, turns a requested change into a description of the existing object, or reverses removal |
| Attribute roles | Which object's part receives each color/material/attribute | Swaps a brown dial and tan strap; drops leather when stated; introduces color or material from project/image context |
| Material versus appearance | Distinguish actual material from style/aesthetic; preserve ambiguous noun phrases | Replaces “made from bamboo” with “bamboo-inspired”; resolves “bamboo design” into appearance-only or material-only; changes “material aesthetic” to physical material |
| Negation and scope | Absence/removal scope, named forbidden feature, and specified body/object part | Narrows “without shearling” to “without shearling lining,” drops a negative, or broadens an edit from accent nails to all nails |
| Quantities and comparisons | Counts, plurality, more/less, denser, only, each/all when asserted, and relative comparison | Changes “more densely covered” into total coverage, adds an all-parts condition, or drops “only”/the unchanged remainder |
| Spatial/temporal/contextual scope | Explicit all-over scope, event/occasion, wearing versus displaying, and image requirements actually stated | Adds a bar background to an outfit-for-a-bar request, changes night out to a generic evening, introduces a model/gender, or adds an unstated spatial relation |
| Retained content and ambiguity | Explicit silhouette/form/color palette/denim wash; broad inspiration versus exact copying | Drops a retained property, interprets “form” as “layout,” strengthens “based on” to exact matching, or interprets a broad “lighting” target as a fixture/setup |

Ordinary lexical paraphrases can pass when they preserve the source constraints. Development examples include plain/basic/simple in the relevant design context, uniform/even/consistent for a haircut on an ordinary reading, and photo/picture/image reference synonyms. A remaining interpretive judgment should be acknowledged in notes. Do not replace this semantic assessment with literal keyword inclusion: the development lexical gate already demonstrated that word matching can reject synonyms and cannot certify meaning.

Quantifiers inside negation require semantic treatment. “Without finger waves” and “remove all finger waves” can express the same absence condition. This does not authorize adding “all” to a positive parts/material request that did not specify it.

## Correction procedure

For each input, check both generated views separately against `t0`, then check the final pair together.

1. Identify the source object/reference binding, edit, target, retained attributes, negation, quantities/comparisons, and unresolved ambiguity.
2. Accept a generated view if no clear addition, deletion, reversal or ambiguity resolution is found. Do not edit merely to make language more fluent or to influence model confidence.
3. If correction is needed, change only the unsupported part and document its semantic reason. Retain the source phrase verbatim when a synonym would resolve ambiguity. For example, keep “bamboo design,” “material aesthetic,” “form,” or a bare ambiguous adjective if that is what the source says.
4. Preserve generic referents and existing ambiguity. Do not infer object subtype, color, material, viewpoint, scene, gender, profession, counts, or relevant-image content from other project knowledge.
5. Two final strings must be nonempty, distinct from one another, and different from the exact original instruction. Conservative near-paraphrases are allowed; lexical diversity is secondary to source fidelity. No minimum semantic novelty or rewrite-length target is introduced.
6. Record every changed view with its exact frozen `before`, revised `after`, and a nonempty reason. Do not change the raw generation or `t0`.
7. If an ambiguity cannot be safely paraphrased, retain its ambiguous source phrase and explain the limitation. If even this cannot produce two faithful distinct strings, flag the case to the coordinator before scoring. Do not silently exclude it, relabel it, substitute another benchmark wording, regenerate under a new prompt, or invent a new review status.

All intended inputs require one explicit decision. `pass` means no text changed; `corrected` means at least one documented view changed. Notes must be nonempty and identify the important checked constraints or unresolved ambiguity. A correction count measures intervention volume, not an independently adjudicated semantic-error rate.

## Decision artifact and validation

Write the existing curation schema:

```json
{
  "source_generation_sha256": "hash of the completed frozen generation file",
  "reviewer": "AI source-only reviewer with project context; no human validation",
  "decisions": [
    {
      "query_id": "exact intended ID",
      "status": "pass or corrected",
      "edits": [
        {
          "view_index": 1,
          "before": "exact frozen generated string",
          "after": "source-faithful replacement",
          "reason": "specific source constraint preserved"
        }
      ],
      "notes": "Nonempty source-only review rationale."
    }
  ]
}
```

For a `pass`, the edits list is empty. Each changed view appears once using index 1 or 2. Bind the decisions to the final completed generation hash, never a partial file. Run the frozen curation helper with the shard's actual expected count. It must verify complete ID coverage, original-input equality, source lineage, exact before-text, string distinctness, and unchanged candidate order/labels/reference grouping. Its lexical and structural validation does not replace the review judgment.

The source generations, raw attempts, rejected responses, input hash, review decisions, reviewed strings, reviewer identity and decision hashes remain preserved. The scored text panel is a separate immutable artifact. No synthetic fixture enters the held-out model cache.

## Freeze and analysis embargo

- The cohort, group/component assignments, gallery, checkpoints, generator/verifier prompts, image settings, model precision, selectors, head/margin scale, budgets, random seeds, metrics, contrasts, bootstrap settings, and success criterion are fixed in `results/heldout_full/protocol.json` before held-out inference.
- Each shard's review and reviewed-input hash must be finalized before that shard is scored. Reviewers never receive held-out score contents or policy comparisons while any assigned review remains open. Primary policy analysis begins only after the entire intended cache is complete and validated.
- Do not revise a reviewed string after score provenance exists. Do not change a prompt, selector or hyperparameter in response to held-out results. Preserve the primary run even if its result is null, negative or inconvenient.
- Identical-request retries and resumption of missing judgment keys are operational recovery, with the same fingerprint and explicit failure history. A bug fix that changes experimental semantics requires a separate versioned experiment; it cannot replace the frozen primary result. Any permitted implementation-only repair must retain its diff, reason and equivalence validation.
- A later methodological revision belongs to a newly defined development experiment. It does not retroactively become the original held-out protocol.

The fixed hypothesis concerns disagreement versus random, entropy and head/margin at 50 judgments per incoming input, together with the development-set one-percentage-point mean-AP non-inferiority margin relative to entropy. Exact interval and joint-criterion settings must match the protocol. The expected 774-input full three-view cache requires 46,440 unique successful verification judgments; each 50-check policy replays 38,700 logical judgments. Generation and untimed AI review are separate costs.

## Course and authorship boundary

This rubric and accompanying AI-assisted research artifacts support the group's own work. They do not establish compliance with the supplied syllabus's requirements for group-authored submitted report text and code. The term-project handout explicitly permits AI assistance for TikZ diagram drafting; that narrow diagram allowance does not certify every other generated artifact for submission. Human/group review, actual contribution statements, and the course's current instructions remain separate from this source-text experimental control.
