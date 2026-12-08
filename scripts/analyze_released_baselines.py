#!/usr/bin/env python3
"""Reanalyse released before/after rankings on strict DEVELOPMENT families only.

This does not run a model and cannot test paraphrase-guided recheck allocation:
the release provides rankings, not the per-wording verifier-score tensor.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE_NAME = 'bge_vl_mllm_s1_retrieval_results_licensed.json'
RERANK_NAME = 'bge_vl_mllm_s1_retrieval_results_licensed_reranked.json'
METRICS = ['mean_ap10', 'worst_ap10', 'ap_range10', 'explicit_negative_rate10',
           'unjudged_fraction10', 'hit20', 'recall20', 'ap_ceiling20',
           'hit50', 'recall50', 'ap_ceiling50']
DISPLAY = {
    'mean_ap10': 'Intent mean AP@10', 'worst_ap10': 'Worst-wording AP@10',
    'ap_range10': 'AP@10 range',
    'explicit_negative_rate10': 'Explicit-negative fraction@10',
    'unjudged_fraction10': 'Unjudged fraction@10',
    'hit20': 'Positive hit@20', 'recall20': 'Positive recall@20',
    'ap_ceiling20': 'AP@10 ceiling from top 20',
    'hit50': 'Positive hit@50', 'recall50': 'Positive recall@50',
    'ap_ceiling50': 'AP@10 ceiling from top 50',
}

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def write_csv(path, rows, fields=None):
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader(); w.writerows(rows)

def dedup_rank(items):
    # Source ranking is never edited; this yields a distinct-candidate view.
    return list(dict.fromkeys(str(x) for x in items))

def query_metrics(rank, positive, negative):
    if not positive:
        raise ValueError('Strict cohort must retain at least one eligible positive')
    if positive & negative:
        raise ValueError('Conflicting labels must be excluded by the audit')
    hits = 0; ap = 0.0
    for k, sig in enumerate(rank[:10], 1):
        if sig in positive:
            hits += 1; ap += hits / k
    result = {
        'ap10': ap / min(10, len(positive)),
        'explicit_negative_rate10': sum(x in negative for x in rank[:10]) / 10,
        'unjudged_fraction10': sum(x not in positive | negative for x in rank[:10]) / 10,
    }
    for k in [20, 50]:
        found = len(set(rank[:k]) & positive)
        result[f'hit{k}'] = float(found > 0)
        result[f'recall{k}'] = found / len(positive)
        result[f'ap_ceiling{k}'] = min(found, 10) / min(len(positive), 10)
    return result

def grouped_bootstrap(intents, reps, seed):
    """Paired cluster bootstrap; estimand is equal-weighted mean over intents.

    Sample reference images with replacement and retain every intent and wording
    for each sampled reference. Unequal intent counts per reference are retained.
    """
    refs = sorted({r['reference_signature'] for r in intents})
    by_ref = {r: [] for r in refs}
    for row in intents:
        by_ref[row['reference_signature']].append(row)
    sums = np.array([[sum(x[f'{method}__{m}'] for x in by_ref[r])
                      for method in ['retrieval', 'released_rerank'] for m in METRICS]
                     for r in refs], dtype=float)
    counts = np.array([len(by_ref[r]) for r in refs])
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(refs), size=(reps, len(refs)))
    means = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)[:, None]
    n = len(METRICS)
    deltas = means[:, n:] - means[:, :n]
    result = {}
    for j, m in enumerate(METRICS):
        result[m] = {
            'retrieval_ci95': np.quantile(means[:, j], [.025, .975]).tolist(),
            'released_rerank_ci95': np.quantile(means[:, n+j], [.025, .975]).tolist(),
            'delta_ci95': np.quantile(deltas[:, j], [.025, .975]).tolist(),
        }
    return result

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path, default=ROOT/'results/data_audit/strict_manifest.jsonl')
    ap.add_argument('--release', type=Path, default=ROOT/'external/pinpoint-dataset')
    ap.add_argument('--output', type=Path, default=ROOT/'results/released_baselines')
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=58612)
    args = ap.parse_args()
    if args.bootstrap < 100:
        raise ValueError('Use at least 100 bootstrap replicates')
    args.output.mkdir(parents=True, exist_ok=True)
    paths = {
        'manifest': args.manifest,
        'gallery': args.release/'index_signatures.txt',
        'retrieval': args.release/'standardized_results'/BASE_NAME,
        'released_rerank': args.release/'standardized_results'/RERANK_NAME,
    }
    rankings = {m: json.loads(paths[m].read_text()) for m in ['retrieval', 'released_rerank']}
    gallery = set(paths['gallery'].read_text().splitlines())
    # Eligibility and the development flag are checked before touching labels.
    candidate_rows = []
    excluded_by_status = defaultdict(int)
    for line in args.manifest.read_text().splitlines():
        row = json.loads(line)
        if not row.get('eligible'):
            excluded_by_status['ineligible'] += 1; continue
        if row.get('split') not in {'development', 'dev'}:
            excluded_by_status['nondevelopment'] += 1; continue
        if row.get('family_size') != 6:
            excluded_by_status['not_six'] += 1; continue
        candidate_rows.append(row)
    families = defaultdict(list)
    for row in candidate_rows:
        families[row['intent_id']].append(row)
    if not families:
        raise ValueError('No eligible exact-six development families')
    for intent, rows in families.items():
        if len(rows) != 6 or len({r['normalized_query_id'] for r in rows}) != 6:
            raise ValueError(f'Incomplete/duplicate six-wording family: {intent}')
        if len({r['reference_signature'] for r in rows}) != 1:
            raise ValueError(f'Multiple references in strict family: {intent}')
    shared_ids = set(rankings['retrieval']) & set(rankings['released_rerank'])
    structure = {'queries_in_both_files': len(shared_ids), 'same_top50_pool': 0,
                 'same_top20_pool': 0, 'duplicates_in_rankings': 0}
    for q in sorted(shared_ids):
        left = rankings['retrieval'][q]['retrieved_items']
        right = rankings['released_rerank'][q]['retrieved_items']
        structure['same_top50_pool'] += int(set(left[:50]) == set(right[:50]))
        structure['same_top20_pool'] += int(set(left[:20]) == set(right[:20]))
        structure['duplicates_in_rankings'] += int(len(left) != len(set(left)))
        structure['duplicates_in_rankings'] += int(len(right) != len(set(right)))
    query_rows = []; intent_rows = []
    labels_cleaned = {'duplicate_positive_entries_removed': 0,
                      'duplicate_negative_entries_removed': 0,
                      'positive_entries_outside_gallery_or_reference_removed': 0,
                      'negative_entries_outside_gallery_removed': 0}
    for intent, rows in sorted(families.items()):
        per_method = defaultdict(list)
        seen_labels = set()
        for row in sorted(rows, key=lambda r:r['normalized_query_id']):
            q = row['normalized_query_id']
            if q not in shared_ids:
                raise ValueError(f'Missing cohort query in paired ranking files: {q}')
            reference = row['reference_signature']
            raw_pos = row['positive_candidates']; raw_neg = row['negative_candidates']
            pos = {str(x) for x in raw_pos} & gallery - {reference}
            neg = {str(x) for x in raw_neg} & gallery
            labels_cleaned['duplicate_positive_entries_removed'] += len(raw_pos)-len(set(raw_pos))
            labels_cleaned['duplicate_negative_entries_removed'] += len(raw_neg)-len(set(raw_neg))
            labels_cleaned['positive_entries_outside_gallery_or_reference_removed'] += len(set(raw_pos))-len(pos)
            labels_cleaned['negative_entries_outside_gallery_removed'] += len(set(raw_neg))-len(neg)
            seen_labels.add((tuple(sorted(pos)), tuple(sorted(neg))))
            for method in ['retrieval', 'released_rerank']:
                rank = dedup_rank(rankings[method][q]['retrieved_items'])
                if len(rank) < 50:
                    raise ValueError(f'Need 50 distinct candidates for {q}/{method}')
                vals = query_metrics(rank, pos, neg)
                if vals['ap10'] > vals['ap_ceiling50'] + 1e-12:
                    raise AssertionError('AP exceeds shortlist ceiling')
                query_rows.append({'query_id': q, 'intent_id': intent,
                                   'reference_signature': reference,
                                   'component_id': row['component_id'], 'method': method,
                                   'eligible_positives': len(pos), 'eligible_negatives': len(neg), **vals})
                per_method[method].append(vals)
        if len(seen_labels) != 1:
            raise ValueError(f'Label inconsistency after cleaning for family {intent}')
        item = {'intent_id': intent, 'reference_signature': rows[0]['reference_signature'],
                'component_id': rows[0]['component_id'], 'wordings': len(rows)}
        for method, vals in per_method.items():
            aps = [v['ap10'] for v in vals]
            metrics = {'mean_ap10': float(np.mean(aps)), 'worst_ap10': min(aps),
                       'ap_range10': max(aps)-min(aps)}
            for m in METRICS[3:]:
                metrics[m] = float(np.mean([v[m] for v in vals]))
            item.update({f'{method}__{k}':v for k,v in metrics.items()})
        intent_rows.append(item)
    ci = grouped_bootstrap(intent_rows, args.bootstrap, args.seed)
    summary = []; delta_rows = []
    for method in ['retrieval', 'released_rerank']:
        for m in METRICS:
            value = float(np.mean([r[f'{method}__{m}'] for r in intent_rows]))
            lo, hi = ci[m][f'{method}_ci95']
            summary.append({'method': method, 'metric': m, 'value': value,
                            'ci95_low': lo, 'ci95_high': hi})
    for m in METRICS:
        delta = float(np.mean([r[f'released_rerank__{m}']-r[f'retrieval__{m}'] for r in intent_rows]))
        lo, hi = ci[m]['delta_ci95']
        delta_rows.append({'metric':m, 'delta':delta, 'ci95_low':lo, 'ci95_high':hi,
                           'delta_percentage_points':100*delta,
                           'ci95_low_percentage_points':100*lo,
                           'ci95_high_percentage_points':100*hi})
    output = {
        'description': 'Released ranking reanalysis on metadata-consistent exact-six DEVELOPMENT families; not semantically certified.',
        'n_intents':len(intent_rows), 'n_wordings':len(candidate_rows),
        'n_reference_images':len({r['reference_signature'] for r in intent_rows}),
        'n_components':len({r['component_id'] for r in intent_rows}),
        'bootstrap_replicates':args.bootstrap, 'bootstrap_seed':args.seed,
        'bootstrap_unit':'reference_image', 'estimand':'equal-weighted intent mean',
        'ci_method':'paired reference-cluster percentile bootstrap',
        'cohort_filter':{'eligible':True,'split':'development/dev','family_size':6},
        'split_exclusions':dict(excluded_by_status), 'label_cleaning_entry_counts':labels_cleaned,
        'structural_comparison_all_query_ids_no_test_labels_used':structure,
        'inputs':{k:{'path':str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p), 'sha256':sha256(p)} for k,p in paths.items()},
        'summary':summary, 'paired_deltas':delta_rows,
        'limitations':[
            'Published rankings reused; no new model inference.',
            'Release reranks a 50-candidate pool; it does not evaluate the proposed 20-candidate/50-judgment method.',
            'No per-wording verifier scores exist in the released ranking files; allocation hypothesis remains untested.',
            'Family membership and release references need semantic/image validation.',
            'No held-out split relevance metrics were computed by this script.',
            'All-third-check averaging is not an oracle performance bound.',
        ]
    }
    write_csv(args.output/'cohort_queries.csv',query_rows)
    write_csv(args.output/'cohort_intents.csv',intent_rows)
    write_csv(args.output/'cohort_metrics.csv',summary)
    write_csv(args.output/'cohort_paired_deltas.csv',delta_rows)
    (args.output/'cohort_summary.json').write_text(json.dumps(output,indent=2)+'\n')
    plot(summary,delta_rows,output)
    write_note(summary,delta_rows,output)
    print(json.dumps({'cohort':{k:output[k] for k in ['n_intents','n_wordings','n_reference_images']},
                      'paired_deltas':delta_rows,'structural_comparison':structure},indent=2))

def plot(summary, deltas, metadata):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chosen = ['mean_ap10','worst_ap10','ap_range10']
    fig, axes = plt.subplots(1,2,figsize=(9.0,3.6),gridspec_kw={'width_ratios':[1.1,1]})
    colors = ['#356384','#df8845']
    x = np.arange(len(chosen)); width=.32
    for j,method in enumerate(['retrieval','released_rerank']):
        records = [next(r for r in summary if r['method']==method and r['metric']==m) for m in chosen]
        y=np.array([r['value'] for r in records])*100
        lo=np.array([r['ci95_low'] for r in records])*100
        hi=np.array([r['ci95_high'] for r in records])*100
        axes[0].bar(x+(j-.5)*width,y,width,color=colors[j],
                    label=['Released retrieval','Released reranking'][j],yerr=[y-lo,hi-y],capsize=3)
    axes[0].set_xticks(x,['Mean AP','Worst AP','AP range'])
    axes[0].set_ylabel('AP@10 (%)');axes[0].legend(frameon=False,fontsize=8)
    records=[next(r for r in deltas if r['metric']==m) for m in chosen]
    y=np.array([r['delta_percentage_points'] for r in records])
    lo=np.array([r['ci95_low_percentage_points'] for r in records]); hi=np.array([r['ci95_high_percentage_points'] for r in records])
    axes[1].errorbar(y,x,xerr=[y-lo,hi-y],fmt='o',color=colors[1],capsize=4)
    axes[1].axvline(0,color='#999999',linewidth=.8)
    axes[1].set_yticks(x,['Mean AP','Worst AP','AP range']);axes[1].invert_yaxis()
    axes[1].set_xlabel('Rerank − retrieval (percentage points)')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'Released baseline diagnostic: {metadata["n_intents"]} development intents / {metadata["n_wordings"]} wordings',fontsize=11)
    fig.text(.5,.01,'Metadata-consistent six-wording families; 95% paired reference-cluster bootstrap intervals. No new model inference.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.05,1,.94])
    dest=ROOT/'results/figures';dest.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest/'baseline_diagnostic.pdf',bbox_inches='tight')
    fig.savefig(dest/'baseline_diagnostic.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

def write_note(summary, deltas, metadata):
    lookup={(r['method'],r['metric']):r for r in summary}
    delta={r['metric']:r for r in deltas}
    rows=['# Released-baseline development reanalysis', '',
          'This is a new analysis of released model rankings, not newly run model inference. It tests whether the published reranking trade-off is observable on a development-only cohort under the project’s own intent-level metrics. It cannot test the proposed paraphrase allocation policy.', '',
          f'Cohort: **{metadata["n_intents"]} metadata-consistent six-wording intents, {metadata["n_wordings"]} inputs, {metadata["n_reference_images"]} reference images, {metadata["n_components"]} leakage components**. Families satisfy the strict release-audit manifest and are development only. Their semantic equivalence and visual correctness remain uncertified. All six wordings appear in both before/after files. No test relevance metrics are computed.', '',
          '| Metric | Released retrieval (%) | Released rerank (%) | Change (pp), 95% paired CI |',
          '|---|---:|---:|---:|']
    for m in METRICS:
        b=lookup['retrieval',m]['value']*100;r=lookup['released_rerank',m]['value']*100;d=delta[m]
        rows.append(f'| {DISPLAY[m]} | {b:.2f} | {r:.2f} | {d["delta_percentage_points"]:+.2f} [{d["ci95_low_percentage_points"]:+.2f}, {d["ci95_high_percentage_points"]:+.2f}] |')
    s=metadata['structural_comparison_all_query_ids_no_test_labels_used']
    rows += ['', '## Interpretation and provenance', '',
        'These rankings use the released BGE-VL-MLLM-S1 before/after pair. The research paper calls its corresponding family MMRet-MLLM-S1; these released artifacts are identified by their exact file names, with no claim of reproducing the paper’s numerical table.', '',
        f'Across {s["queries_in_both_files"]} matching query IDs, the top-50 candidate sets are identical for {s["same_top50_pool"]}; top-20 sets are identical for only {s["same_top20_pool"]}. This structural check uses ranking identities only. Released reranking therefore operates across the top 50, and its scores cannot stand in for the proposed top-20/50-judgment experiment.', '',
        'Mean AP is averaged over six inputs within an intent and then equally over intents. Worst AP is the minimum over six wordings; range is max minus min. AP@10 divides accumulated hit precisions by min(10, number of distinct eligible gallery positives). Duplicate label entries are removed in memory; out-of-gallery labels are excluded, and reference images cannot earn positive credit. Explicitly labeled reference-image negatives remain negatives when the released rankings return them. Known hard negatives occupy ranks and are counted as a fraction of ten. Unjudged candidates earn no positive AP credit and are reported separately. Zero-positive shortlists remain in every average.', '',
        'Positive hit@K means any known positive in the first K; recall@K is the fraction of all distinct eligible positives present. The AP@10 ceiling places every known shortlist positive first and equals min(10, shortlist positives)/min(10, total eligible positives). This is a label-informed diagnostic, not a deployable ranking.', '',
        f'All change intervals use {metadata["bootstrap_replicates"]:,} paired bootstrap resamples of reference images (seed {metadata["bootstrap_seed"]}), retaining all intents and wording rows per sampled reference. The estimand remains equal-weighted over intents, including references with multiple intents. Percentile 95% intervals describe this cohort; they do not correct release correspondence errors or certify semantic families.', '',
        '## Limits and next experiment', '',
        'The official all-file evaluator output in `results/released_baselines/official_metrics.csv` provides a separate raw-release context. It has different cohort selection, duplicate-label treatment, and a Precision@10 range grouped by reference pair; its values must not be compared as if they were the same estimand. GPT artifacts miss 69 released query IDs, whereas this paired development analysis requires complete query alignment.', '',
        'A genuine allocation test still requires frozen-model scores for three equivalent instructions on each of the same twenty candidates. Cache all 60 judgments once and replay 50-judgment random, entropy, disagreement, and cutoff-distance selectors. Generated rewrite validity must be audited separately. A 60-judgment complete mean is a higher-cost reference, not an oracle upper bound.', '',
        '## Reproduce', '', '```bash',
        '.venv311/bin/python scripts/analyze_released_baselines.py',
        '```', '',
        'Inputs and SHA-256 hashes, cohort metadata, and complete interval values are in `results/released_baselines/cohort_summary.json`. Query-level and intent-level CSVs preserve reviewable evidence. Original release files are never edited.', '']
    (ROOT/'research/baseline_reanalysis.md').write_text('\n'.join(rows))

if __name__=='__main__':
    main()
