# Reproduction guide

The [CPU replay](../README.md#reproduce-the-results-on-cpu) is the way to regenerate the reported scientific comparisons. It uses the realized LinCIR shortlists, Qwen judgments and public PinPoint annotations from the original study. The [GPU workflow](#rerun-the-main-model-stages-on-a-cuda-host) regenerates candidate retrieval and pointwise scores with the pinned models. The automated replay checks the headline metrics and gates. Physical journal integrity, scheduler history and model-runtime records are documented in the archived analyses.

## What goes in and what comes out

| Study | Recorded inputs | Replay outputs under the requested output directory |
|---|---|---|
| Development allocation | [Merged score cache](../results/development_full/model_scores.jsonl) and [recorded policy replay](../results/development_full/policy_comparison.json) | `development_full/policy_comparison.json` with ten policies, family metrics and intervals. `development_full/posthoc_cost_contrasts.json` with the Original20 comparison |
| Held-out allocation | [Merged score cache](../results/heldout_full/model_scores.jsonl), [analysis plan](../results/heldout_full/analysis_plan.json) and [original policy replay](../results/heldout_full/policy_comparison.json) | `heldout_full/policy_comparison.json`, `primary_decision.json` and `secondary_cost_contrasts.json` |
| Development breadth | Development allocation cache, [next 30 candidate scores](../results/breadth_development/novel_scores.jsonl) and [top-100 retrieval manifest](../results/breadth_development/coverage/top100_manifest.jsonl) | `breadth_development/analysis.json` and `breadth_results.png` / `.pdf` |
| Breadth supplement | [Top-50 original wording cache](../results/breadth_fresh/model_scores.jsonl) and [supplement protocol](../results/breadth_fresh/protocol.json) | `breadth_fresh/analysis.json` with paired AP and the original prospective decision |
| Group-comparative admission | [Candidate groups](../results/gca_development/manifest.json), [setwise answer logits](../results/gca_development/setwise_scores.jsonl) and [development breadth scores](../results/breadth_development/rankings.jsonl) | `gca_development/analysis.json` and `per_query_policy_metrics.csv` |
| Adaptive depth | [Development features and targets](../results/adaptive_depth/development_inputs.jsonl), [retrospective supplementary inputs](../results/adaptive_depth/retrospective_supplement_inputs.jsonl) and [protocol](../results/adaptive_depth/protocol.json) | `adaptive_depth/analysis.json`, grouped folds, inner selections, out-of-fold predictions, a final model and component/query metrics |

JSONL files have one JSON object per line. Each original pointwise cache row holds a query ID, wording family, reference component, ordered candidate IDs, known positive and explicit-negative ID lists, and a 20×3 score array. Its rows are candidates in retrieval order, and its columns are the incoming instruction, first reviewed rewrite and second reviewed rewrite. Breadth caches contain one original-instruction score per candidate. The development breadth cache holds ranks 21–50, and the supplement cache holds ranks 1–50. The 1,296 setwise records identify the query, group and image order, with candidate-label mappings and the Qwen answer logits in `result`.

The [adaptive evaluator](../scripts/evaluate_adaptive_depth.py) uses the prepared AP gains at K=30, 40 and 50 relative to K=20 as training targets. Each outer-fold prediction uses only that query’s early features and the fit from the other components. The final model exported by the run is fitted separately on all 36 development components. The supplementary application of that model is retrospective.

The years, absolute paths and Slurm identifiers in the archived JSON and batch scripts document the historical runs. Original journals and galleries can live on the source cluster or a separate data volume. Repository-relative CPU replay needs only the inputs in the table above. The original mergers and full provenance auditors expect additional score journals, external model and data artifacts, and the path layout named in the provenance.

## Rerun the main model stages on a CUDA host

The original retrieval used FP16 CLIP/LinCIR with eager attention and TF32 disabled. Original three-wording verification used BF16 Qwen, SDPA, batch size 2, seed 586 and image bounds 200,704–401,408 pixels. The checkpoint payload is about 16.6 GB. Allow GPU memory for the model plus activations, and disk for the images, gallery embeddings and per-judgment output. Fresh runs record their own input and runtime provenance. GPU architecture, package versions, available image bytes and floating-point kernels can affect scores or rank ties.

### 1. Install the inference environment

```bash
python3.11 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.5.1+cu121 torchvision==0.20.1+cu121
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
  -r requirements-inference.txt requests==2.34.2
```

See the [original inference environment record](../results/model_pilot/inference_environment.freeze.txt), [model shard checksums](../results/model_pilot/model_checksums.json) and [precision model-integrity record](../results/precision_probe/model_integrity.json).

### 2. Stage PinPoint, LinCIR and the model files

Run from the repository root. Gallery staging reads the index from the pinned PinPoint checkout and records download and decode failures. The LinCIR loader checks the upstream repository revision and the downloaded model weights.

```bash
mkdir -p external local-data/models
git clone https://github.com/pinterest/pinpoint-dataset.git external/pinpoint-dataset
git -C external/pinpoint-dataset checkout --detach 059d6e4ae191d3f0775cbe2e9cf77baa0e714126
git clone https://github.com/navervision/lincir.git external/lincir
git -C external/lincir checkout --detach 1dec42d118da816be2a43fd43cc0746e05f63881

hf download openai/clip-vit-large-patch14 config.json model.safetensors preprocessor_config.json \
  --revision 32bd64288804d66eefd0ccbe215aa642df71cc41 --local-dir local-data/models/clip
hf download navervision/zeroshot-cir-models lincir_large.pt \
  --revision 5118df4683de6efa09f8e5336d86ca626ed21c44 --local-dir local-data/models/lincir
hf download stabilityai/stable-diffusion-xl-base-1.0 \
  --revision 462165984030d82259a11f4367a4eed129e94a7b \
  --include 'tokenizer_2/*' --local-dir local-data/models/tokenizer
hf download Qwen/Qwen2.5-VL-7B-Instruct \
  --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
  --include '*.json' '*.safetensors' 'merges.txt' --local-dir local-data/models/qwen

python scripts/prepare_full_gallery.py \
  --scratch-root local-data/gallery --output local-data/gallery-manifest
```

The gallery directory will contain `images/<signature>.jpg`. If CDN availability changes, compare the new staging summary and failed signatures with the recorded [summary](../results/full_gallery/staging_summary.json) and [failed-image ledger](../results/full_gallery/failed_images.jsonl). Public data and upstream model terms are documented by their publishers. [PinPoint release](https://github.com/pinterest/pinpoint-dataset/tree/059d6e4ae191d3f0775cbe2e9cf77baa0e714126) · [LinCIR code](https://github.com/navervision/lincir/tree/1dec42d118da816be2a43fd43cc0746e05f63881) · [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)

### 3. Regenerate the development candidate shortlist

The development query panel is already fixed. The following run encodes the gallery and retrieves the top 20 for its 216 queries. Compare `query_id` and `candidate_ids` in the new manifest with the archived [development retrieval manifest](../results/development_full/lincir/retrieval_manifest.jsonl).

```bash
python scripts/run_lincir_full_gallery.py \
  --queries results/development_full/queries.jsonl \
  --gallery local-data/gallery-manifest/fullgallery_manifest.jsonl \
  --images local-data/gallery/images \
  --cache-dir local-data/gallery-embeddings \
  --clip-path local-data/models/clip \
  --phi-path local-data/models/lincir/lincir_large.pt \
  --tokenizer-path local-data/models/tokenizer/tokenizer_2 \
  --output local-data/development-retrieval
```

The original [held-out retrieval](../scripts/run_lincir_heldout.py) and [supplementary top-50 retrieval](../scripts/run_lincir_breadth_fresh.py) entry points and their Slurm jobs are retained. Their historical contracts expect the original absolute paths and linked source hashes. The archived [held-out manifest](../results/heldout_full/lincir/retrieval_manifest.jsonl) and [supplement manifest](../results/breadth_fresh/lincir/retrieval_manifest.jsonl) are the exact candidate lists for score replay. For candidate-matched Qwen scoring on a new host, use the reviewed inputs in the next step.

### 4. Collect new pointwise scores on the archived candidates

Start with one reviewed query to verify the GPU environment. The preparation script copies the original candidate order and two reviewed texts, and maps image signatures to the staged gallery. The scorer records all three sets of 20 judgments and writes its JSONL cache, logits journal and provenance beside the destination.

```bash
python scripts/prepare_local_verifier_inputs.py \
  --reviewed results/development_full/shards/shard_0/reviewed_rewrites.jsonl \
  --images local-data/gallery/images --limit 1 \
  --output local-data/smoke-reviewed-inputs.jsonl

python scripts/run_local_verifier.py \
  --inputs local-data/smoke-reviewed-inputs.jsonl \
  --output local-data/smoke-pointwise-scores.jsonl \
  --model-path local-data/models/qwen \
  --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
  --batch-size 2 --seed 586 --min-pixels 200704 --max-pixels 401408
```

For a complete panel, use all four development shards or all eight held-out shards. This example collects the held-out panel sequentially. Each output file has its own resumable collection journal. Use a distinct output directory for each independent run.

```bash
set -e
replay_dir=local-data/heldout-gpu
mkdir -p "$replay_dir"
for shard in results/heldout_full/shards/shard_*/reviewed_rewrites.jsonl; do
  shard_name=$(basename "$(dirname "$shard")")
  inputs="$replay_dir/$shard_name-reviewed.jsonl"
  if [ ! -f "$inputs" ]; then
    python scripts/prepare_local_verifier_inputs.py \
      --reviewed "$shard" --images local-data/gallery/images --output "$inputs"
  fi
  python scripts/run_local_verifier.py \
    --inputs "$inputs" --output "$replay_dir/$shard_name-scores.jsonl" \
    --model-path local-data/models/qwen \
    --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
    --batch-size 2 --seed 586 --min-pixels 200704 --max-pixels 401408
done
cat "$replay_dir"/shard_*-scores.jsonl > "$replay_dir"/panel-scores.jsonl
python scripts/run_policy_replay.py \
  --cache "$replay_dir"/panel-scores.jsonl \
  --output "$replay_dir"/policy-comparison.json \
  --expected-wordings 6 --random-seeds 10 --bootstrap 2000 --seed 586
```

For fresh rewrite generation, pass an `inputs.jsonl` shard to the preparation script with `--original`, then pass the relocated copy to the verifier with `--generate-rewrites --rewrite-system-file prompts/rewrites_v2.txt --enforce-anchor-gate`. The completed study used explicit review decisions for every query before verification. The supplied `reviewed_rewrites.jsonl` files already capture those exact texts. [Development curation](../scripts/curate_development_rewrites.py) · [Held-out curation](../scripts/curate_heldout_rewrites.py) · [Review rubric](../research/heldout_review_rubric.md)

## Original follow-up collectors

| Collection | Original entry points | Inputs and cost |
|---|---|---|
| Breadth development and supplement | [Breadth collector](../scripts/run_breadth_verifier.py) · [Merger](../scripts/merge_breadth_scores.py) · [Development job](../scripts/slurm/breadth_verifier.sbatch) · [Supplement job](../scripts/slurm/breadth_fresh_verifier.sbatch) | `results/breadth_development/shards/` fixes ranks 21–50 for 216 queries (6,480 judgments). `results/breadth_fresh/shards/` fixes ranks 1–50 for 96 queries (4,800 judgments). Both use the original wording |
| Group-comparative admission | [Setwise collector](../scripts/run_gca_development.py) · [Merger](../scripts/merge_gca_development.py) · [Batch script](../scripts/slurm/gca_development.sbatch) | Four shards of 306 new contexts. Another 72 observations originated in the earlier pilot. The pointwise controls use the development breadth scores |
| Adaptive depth | [Preparation](../scripts/prepare_adaptive_depth.py) · [Evaluation](../scripts/evaluate_adaptive_depth.py) · [Online wrapper](../src/adaptive_depth_pipeline.py) | CPU fitting and cached score replay. The completed study collected zero additional Qwen judgments |

The first two collectors verify prescore dependencies and absolute paths recorded in their protocols. A fresh-site collection needs locally staged images and a new site-specific execution contract. Its scores have their own provenance. Use the archived caches for the exact published numerical results. The prepared precision and change/keep pilot sources are included for inspecting the designs and have no completed score caches.

## Source and report checks

```bash
python -m unittest discover -s tests -p test_budgeted_cir.py
python -m unittest discover -s tests -p 'test_gca_development*.py'
python -m unittest discover -s tests -p 'test_adaptive_depth*.py'
python -m unittest discover -s tests
```

The full suite also covers the prepared pilots and skips the Torch-specific cases when PyTorch is absent.

The [editable report](report-source/study-report.tex) uses frozen result tables and a TikZ architecture. With a TeX Live installation that includes LaTeX, Latin Modern and TikZ, build it twice to resolve cross-references.

```bash
(
  cd docs/report-source
  pdflatex -halt-on-error -interaction=nonstopmode study-report.tex
  pdflatex -halt-on-error -interaction=nonstopmode study-report.tex
)
```
