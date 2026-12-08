# When Does Extra Verification Help Composed Image Retrieval?

Given a reference image and an instruction such as “keep the chair’s curved arms and use green fabric,” composed image retrieval (CIR) ranks existing gallery images by how well they satisfy the request. This study asks whether a frozen vision–language model can use its verification budget more effectively by **rechecking uncertain candidates**, **checking more candidates**, or **choosing the verification depth per query**.

On the original held-out panel, checking the first 20 LinCIR candidates once with Qwen raised mean AP@10 from **18.59% to 26.11%**. The 50-check disagreement policy reached **26.16%**, with slightly lower worst-wording AP than the 20-check policy. The disagreement policy missed its joint success criterion against matched-budget selectors. Broader verification improved the development result, and the same-dataset supplementary check did not confirm the gain. The comparative admission and adaptive-depth policies also missed their development gates.

[Study report (PDF)](docs/study-report.pdf) · [Project guide (PDF)](docs/project-guide.pdf) · [Architecture (PDF)](docs/verification-architecture.pdf) · [Experiment files and GPU instructions](docs/reproduction.md)

## Reproduce the results on CPU

Use Python 3.11 from the repository root. The archived model scores, shortlists and public labels needed for this replay are included. Replay requires no model downloads, GPU, Slurm installation or PinPoint image files.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-replay.txt
python scripts/reproduce_results.py
```

The command recomputes policy metrics, paired intervals and decision gates for the six analyses below. It checks them against the recorded results and exits with an error on a mismatch. Reruns write to a new directory chosen with `--output`. Adaptive-depth replay reruns the grouped ridge fits and exports the fitted controller and out-of-fold predictions.

```bash
python scripts/reproduce_results.py --study heldout_full --output reproduced/heldout-only
python scripts/reproduce_results.py --study gca_development --study adaptive_depth \
  --output reproduced/development-followups
python -m unittest discover -s tests -p test_budgeted_cir.py
```

| Study argument | Recomputes | Recorded evidence |
|---|---|---|
| `development_full` | Ten allocation policies, paired intervals and the exploratory Original20 cost comparison | [Analysis](results/development_full/analysis_summary.json) · [Policy table](results/development_full/policy_metrics.csv) |
| `heldout_full` | Ten allocation policies, the frozen H1 decision and secondary cost contrasts | [Analysis](results/heldout_full/analysis_summary.json) · [Decision](results/heldout_full/primary_decision.json) |
| `breadth_development` | Five policies, grouped intervals and the development advancement gate | [Analysis](results/breadth_development/analysis_summary.json) · [Policy table](results/breadth_development/policy_metrics.csv) |
| `breadth_fresh` | Three policies and the prospective supplementary criterion | [Analysis](results/breadth_fresh/analysis_summary.json) · [Decision](results/breadth_fresh/primary_decision.json) |
| `gca_development` | Setwise admission, pointwise controls, order ablations, 204-input sensitivity and progression gate | [Analysis](results/gca_development/analysis_summary.json) · [Independent audit](results/gca_development/independent_audit.json) |
| `adaptive_depth` | Nested grouped ridge fits, fixed-depth and matched-cost controls, feasibility gate and retrospective supplement | [Analysis](results/adaptive_depth/analysis.json) · [Independent audit](results/adaptive_depth/independent_audit.json) |

## Pipeline and experimental design

PinPoint reports sensitivity to native paraphrases even when pointwise reranking improves average retrieval. That motivates the study’s controlled comparison of which candidates to verify under a third wording. AMBER allocates listwise calls across candidate subsets, and UniCVR adapts how many candidates to score. Together they motivate examining the type of evidence acquired as well as the number of calls. [PinPoint](https://arxiv.org/abs/2603.04598) · [AMBER](https://arxiv.org/abs/2610.02831) · [UniCVR](https://arxiv.org/abs/2604.20318)

1. **Retrieve candidates.** Frozen LinCIR and its matching CLIP ViT-L/14 encoder represent the reference image and incoming instruction in a shared embedding space. Similarity scores determine the initial gallery ranking.
2. **Verify candidates.** Frozen Qwen2.5-VL-7B-Instruct sees the reference image, one candidate and one wording. The pointwise scorer uses `sigmoid(True_logit − False_logit)` at the first assistant answer token. The result is a ranking score with no probability-calibration claim.
3. **Allocate judgments and rerank.** A policy chooses which images or wordings to verify. The original top-20 policies average the available scores for each candidate and break ties with the initial retrieval order. Follow-up policies change candidate depth or admit challengers.
4. **Evaluate.** AP@10 uses known positives from PinPoint. The evaluation also tracks explicit negatives and unjudged results separately. The six native paraphrases are distinct incoming queries grouped into families. The two internal rewrites are generated from each incoming instruction and reviewed against that instruction. Other benchmark wordings stay outside the verifier context.

### Fixed-budget disagreement

The experiment fixes the candidate identities, two initial judgments per candidate, reviewed rewrites and averaging rule. The disagreement selector uses the ten largest absolute differences between the original and first-rewrite scores. It adds a third score for those ten candidates, averaging three scores there and retaining the two-score mean for the other ten.

Random, entropy and head/margin selectors receive the same 50-check budget. Boundary and rank-impact selectors provide additional controls. Retrieval-only, Original20, two-wording mean and uniform three-wording mean give reference points at 0, 20, 40 and 60 checks. The experiment physically collected all 60 scores per query so each selector could be replayed on the same evidence. The reported policy budgets count only the judgments each policy uses. [Held-out analysis plan](results/heldout_full/analysis_plan.json) · [Policy implementation](src/budgeted_cir.py)

| Held-out policy | Logical checks / input | Mean AP@10 (%) | Worst-wording AP@10 (%) |
|---|---:|---:|---:|
| LinCIR retrieval | 0 | 18.5875 | 8.8825 |
| Original20 | 20 | 26.1122 | 13.9397 |
| Two-wording mean | 40 | 26.1823 | 13.5850 |
| Random50 | 50 | 26.0944 | 13.6062 |
| Entropy50 | 50 | 26.0579 | 13.5428 |
| Head/margin50 | 50 | 26.0969 | 13.5156 |
| **Disagreement50** | **50** | **26.1569** | **13.8609** |
| Boundary50 | 50 | 26.2114 | 13.7008 |
| Rank-impact50 | 50 | 26.0610 | 13.7743 |
| Uniform three-wording mean | 60 | 26.0704 | 13.5443 |

The frozen H1 required positive lower interval bounds against random, entropy and head/margin on worst-wording AP, plus a lower bound above −1 percentage point on mean AP against entropy. Random and entropy passed the robustness contrasts. Head/margin’s interval crossed zero at **+0.3453 pp [−0.0530, +0.8052]**, so the joint rule failed. Against Original20, the mean AP difference was **+0.0447 pp [−0.2230, +0.3376]** at 2.5× as many logical checks. [Frozen decision](results/heldout_full/primary_decision.json) · [Secondary contrasts](results/heldout_full/secondary_cost_comparisons.json)

![Held-out policy metrics and paired intervals](results/heldout_full/heldout_results.png)

### Breadth, comparative admission and adaptive depth

| Study | Comparison | Mean AP difference in pp with paired 95% interval | Decision |
|---|---|---:|---|
| Breadth development, 216 inputs | Original50 vs. Original20 | +3.4407 [+0.8916, +6.2602] | Development advancement passed |
| Breadth supplement, 96 inputs | Original50 vs. Original20 | −0.5350 [−3.0088, +1.9923] | Supplementary criterion failed |
| Group-comparative admission, 216 inputs | Admission vs. Original50 | −3.5440 [−6.6508, −0.8855] | Progression gate failed |
| Adaptive depth, 216 inputs | Fitted router vs. Original50 | −0.3553 [−1.2898, +0.3417] | Feasibility gate failed |
| Adaptive depth, 216 inputs | Fitted router vs. blind matched-cost control | +0.0935 [−0.1655, +0.3585] | Superiority condition failed |

- **Breadth.** Original50 scores the first 50 candidates once each with the incoming instruction, then sorts all 50. Development reuses Original20 scores and adds ranks 21–50. The 96-input supplement collects all 50 scores per input on distinct PinPoint reference components. [Development evidence](results/breadth_development/analysis_summary.json) · [Supplementary evidence](results/breadth_fresh/analysis_summary.json)
- **Group-comparative admission (GCA).** Three groups of eight challengers compete for incumbent positions 1, 5 and 10. Each group is judged in both image orders and can make one replacement. The policy uses 20 pointwise prompts plus six ten-image prompts, for 26 prompts and 100 image presentations per input. The controller accepted 373 replacements and increased explicit-negative exposure versus Original50 by 2.2222 pp. [Controller](src/grouped_setwise_admission.py) · [Full analysis](results/gca_development/analysis_summary.json)
- **Adaptive depth.** A ridge router fits three AP-gain predictors from 12 features available after the first 20 verifier checks and top-50 retrieval. It chooses K ∈ {20, 30, 40, 50} using predicted gain minus a cost penalty, then sorts all K verified candidates. Six outer and five inner component folds keep the development predictions out of fold. Mean depth was 46.3889, a 7.22% reduction in logical checks from Original50. Deployment latency was unmeasured. Four of six feasibility conditions failed. [Router](src/adaptive_depth_router.py) · [Full analysis](results/adaptive_depth/analysis.json)

Two later pilots specify a BF16/FP32 answer-head comparison and a fixed-20 change/keep decomposition. They contain prepared inputs, protocols and implementation code. Both produced zero new model outputs. [Precision protocol](results/precision_probe/protocol.json) · [Change/keep design](results/change_keep_pilot/design_freeze.json)

## Data, metrics and scope

PinPoint provides instructions, native paraphrases, known positives and explicit negatives. The study pinned the release to `059d6e4ae191d3f0775cbe2e9cf77baa0e714126`. A release audit flagged 3,410 rows with changed reference signatures, including a 754-row subset whose historical references collapsed to one current identity. The project screened for compatible reference metadata, complete wording families and disjoint public label sets. The gallery staging attempt covered 109,600 signatures and decoded 109,598 images. [Pinned release](https://github.com/pinterest/pinpoint-dataset/tree/059d6e4ae191d3f0775cbe2e9cf77baa0e714126) · [Release audit](results/data_audit/summary.json) · [Gallery staging](results/full_gallery/staging_summary.json)

| Panel | Incoming inputs | Wording families | Reference components |
|---|---:|---:|---:|
| Main development | 216 | 36 | 36 |
| Main held-out | 774 | 129 | 123 |
| Breadth supplement | 96 | One incoming wording per component | 96 |

AP@10 is the sum of precision at ranks 1–10 that contain known positives, divided by the smaller of 10 and the number of known positives for the query. Mean AP averages incoming-query AP. Worst-wording AP takes each complete family’s minimum over its six wordings and averages those minima. Random50 first computes family minima per seed, then averages over ten fixed seeds.

Paired 95% percentile intervals resample complete reference components, preserving all linked families and wordings. The held-out panel has one seven-family component. Allocation and breadth use 2,000 replicates, and GCA and adaptive depth use 10,000. The intervals condition on the screened cohorts, public labels and observed model outputs. The supplement uses the same dataset and gallery and supports a mean-AP comparison at one wording per component.

The main pointwise collections contain **70,680 recorded judgments** across the original development and held-out panels and both breadth panels. Rewrite generation and review, earlier pilots and GCA setwise prompts have separate costs. Logical checks, model prompts, image presentations and wall time are separate measures.

## Repository map

| Path | Contents |
|---|---|
| [`src/`](src/) | Ranking policies, grouped admission, adaptive features and router, and prepared pilot modules |
| [`scripts/`](scripts/) | Portable replay, original retrieval and scorer entry points, cache collection and analysis |
| [`scripts/slurm/`](scripts/slurm/) | Original Leonardo batch scripts and recorded resource settings |
| [`results/`](results/) | Score caches, cohort manifests, policy tables, protocols and plots grouped by experiment |
| [`prompts/`](prompts/) | Versioned rewrite, setwise and semantic prompts |
| [`tests/`](tests/) | Original policy and analysis test files |
| [`docs/`](docs/) | Reproduction walkthrough, readable reports and editable LaTeX |
| [`research/`](research/) | Frozen analysis plans and review specifications referenced by the experiments |

The archived paths and file names are preserved where a frozen protocol binds them. Start with `scripts/reproduce_results.py` for repository-relative CPU replay. The [artifact and command guide](docs/reproduction.md) identifies the files behind each experiment and their inputs.

## Authors and upstream work

Aybars Buğra Aksoy, Orhun Altay and Afşin Sıddık Atçeken.

- **PinPoint** by Rohan Mahadev, Joyce Yuan, Patrick Poirson, David Xue, Hao-Yu Wu and Dmitry Kislyuk supplies the benchmark annotations and the closest pointwise verifier precedent. Bundled manifests and caches contain selected queries, public labels and derived rankings or model scores. The upstream dataset is CC BY 4.0. [Paper](https://arxiv.org/abs/2603.04598) · [Dataset](https://github.com/pinterest/pinpoint-dataset) · [Data license](docs/pinpoint-data_license.txt)
- **LinCIR** supplies the frozen composed retriever. The project uses the public ViT-L projection, matching CLIP and the corresponding tokenizer. [Official LinCIR implementation](https://github.com/navervision/lincir)
- **Qwen2.5-VL-7B-Instruct** supplies rewrite generation and visual judgments. [Pinned model card](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)
