"""Generate report-only inputs from a complete, hash-validated held-out analysis."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def generate_heldout_inputs():
    base=ROOT/'results/heldout_full';report=ROOT/'report';path=base/'analysis_summary.json'
    generated=report/'generated_heldout_numbers.tex'
    if not path.exists():
        if generated.exists():raise ValueError('Held-out report macros exist without their measured source')
        return False
    a=json.loads(path.read_text())
    if (a.get('inputs'),a.get('families'),a.get('reference_groups'),a.get('heldout_inputs_used'))!=(774,129,123,True):
        raise ValueError('Need the complete intended held-out analysis')
    if not a['arithmetic_validation'].startswith('Passed') or a['runtime']['physical_verifier_judgments']!=46440:
        raise ValueError('Held-out arithmetic and actual judgment validation required')
    bindings={'cache':base/'model_scores.jsonl','comparison':base/'policy_comparison.json',
              'merge_provenance':base/'model_scores.jsonl.provenance.json',
              'analysis_script':ROOT/'scripts/analyze_heldout_full.py','policy_implementation':ROOT/'src/budgeted_cir.py'}
    for key,p in bindings.items():
        if a['source_hashes'][key]!=sha(p):raise ValueError('Stale held-out source: '+key)
    for key,p in [('protocol',base/'protocol.json'),('analysis_plan',base/'analysis_plan.json'),('global_review_closure',base/'review_closure.json')]:
        if a[key]['sha256']!=sha(p):raise ValueError('Changed held-out freeze artifact: '+key)
    plan=json.loads((base/'analysis_plan.json').read_text())
    for rel,digest in plan['frozen_files'].items():
        if sha(ROOT/rel)!=digest:raise ValueError('Changed analysis dependency: '+rel)
    rt=a['runtime'];p=a['policies'];retr=p['retrieval']
    z=774*(1-retr['shortlist_hit20'])
    if abs(z-round(z))>1e-6:raise ValueError('Nonintegral held-out zero-positive count')
    integers={'HeldoutComplete':1,'HeldoutInputs':774,'HeldoutFamilies':129,'HeldoutComponents':123,
              'HeldoutImages':a['gallery_images'],'HeldoutJudgments':46440,'HeldoutLogicalCalls':38700,
              'HeldoutEdits':rt['reviewed_rewrite_strings_edited'],
              'HeldoutEditedInputs':rt['inputs_with_post_edits'],'HeldoutZeroPools':round(z),
              'HeldoutZeroHelpInputs':a['third_check_utility']['disagreement']['zero_isolated_help_inputs']}
    numbers={'HeldoutOriginalMeanAP':100*p['original']['mean_ap10'],
             'HeldoutDisagreementMeanAP':100*p['disagreement']['mean_ap10'],
             'HeldoutOriginalWorstAP':100*p['original']['worst_wording_ap10'],
             'HeldoutDisagreementWorstAP':100*p['disagreement']['worst_wording_ap10'],
             'HeldoutHitTwenty':100*retr['shortlist_hit20'],
             'HeldoutRecallTwenty':100*retr['shortlist_positive_recall20'],
             'HeldoutCeiling':100*retr['shortlist_ap10_ceiling'],
             'HeldoutForwardSeconds':rt['summed_gpu_forward_seconds'],
             'HeldoutPreprocessSeconds':rt['summed_preprocessing_seconds'],
             'HeldoutPeakGiB':rt['max_peak_allocated_bytes']/2**30,
             'HeldoutMaxWorkerMinutes':rt['maximum_recorded_worker_wall_seconds']/60,
             'HeldoutSumWorkerMinutes':rt['sum_recorded_worker_wall_seconds']/60,
             'HeldoutGenGPUSeconds':rt['rewrite_generation_gpu_seconds'],
             'HeldoutHelpfulChecks':a['third_check_utility']['disagreement']['mean_selected_helpful'],
             'HeldoutHarmfulChecks':a['third_check_utility']['disagreement']['mean_selected_harmful']}
    lines=['% Generated from complete validated held-out model data.']
    lines += [r'\newcommand{\%s}{%s}'%(k,f'{v:,}') for k,v in integers.items()]
    lines += [r'\newcommand{\%s}{%s}'%(k,f'{v:,.2f}') for k,v in numbers.items()]
    met=a['frozen_primary_decision']['overall_frozen_criterion_met']
    lines.append(r'\newcommand{\HeldoutCriterionText}{The frozen held-out joint success criterion was '+('met' if met else 'not met')+'.}')
    positive=[];uncertain=[];negative=[]
    for c,label in [('random','random'),('entropy','entropy'),('head_margin','head/margin')]:
        lo,hi=a['primary_contrasts'][f'disagreement_minus_{c}:worst_wording_ap10']['ci95']
        (positive if lo>0 else negative if hi<0 else uncertain).append(label)
    def words(xs):return ' and '.join(xs) if len(xs)<3 else ', '.join(xs[:-1])+', and '+xs[-1]
    clauses=[]
    if positive:clauses.append('Nominal worst-wording intervals favor disagreement over '+words(positive)+'.')
    if uncertain:clauses.append('The '+words(uncertain)+' comparison'+('s include' if len(uncertain)>1 else ' includes')+' zero.')
    if negative:clauses.append('Intervals favor '+words(negative)+' over disagreement.')
    lines.append(r'\newcommand{\HeldoutComparisonText}{'+' '.join(clauses)+'}')
    lines.append(r'\newcommand{\HeldoutLabelMass}{'+f"{rt['label_mass']['mean']:.6f}"+'}')
    resumed=rt['workers_resumed_before_final_summary']
    note=('Incomplete workers resumed with identical frozen requests. Timings sum logged completed batches; interrupted in-flight work may be unrecorded, and allocation/restart costs are retained in the run ledger.' if resumed else '')
    lines.append(r'\newcommand{\HeldoutResumeNote}{'+note+'}')
    generated.write_text('\n'.join(lines)+'\n')
    names={'retrieval':'LinCIR retrieval','original':'Original wording','two_view':'Two-wording mean',
           'random':'Random (10 seeds)','entropy':'Entropy','disagreement':'Disagreement',
           'head_margin':'Head/margin','boundary':'Rank-10 boundary','rank_impact':'Rank-impact heuristic','uniform':'Uniform three-wording'}
    rows=[r'\small',r'\begin{tabular}{@{}lrrrrr@{}}',r'\toprule',
          r'Policy & Checks & Mean AP & Worst AP & AP range & Neg.@10\\',r'\midrule']
    for key,label in names.items():
        v=p[key];rows.append(f"{label} & {v['verifier_calls_per_input']} & "+' & '.join(f'{100*v[m]:.2f}' for m in ('mean_ap10','worst_wording_ap10','ap10_range','explicit_negative_rate10'))+r'\\')
    rows += [r'\bottomrule',r'\end{tabular}',r'\normalsize']
    (report/'generated_heldout_table.tex').write_text('\n'.join(rows)+'\n')
    rows=[r'\small',r'\begin{tabular}{@{}lll@{}}',r'\toprule',r'Disagreement minus & Metric & Change [95\% paired CI]\\',r'\midrule']
    for control,metric,label in [('random','worst_wording_ap10','Worst AP'),('entropy','worst_wording_ap10','Worst AP'),('head_margin','worst_wording_ap10','Worst AP'),('entropy','mean_ap10','Mean AP (NI guard)')]:
        c=a['primary_contrasts'][f'disagreement_minus_{control}:{metric}'];lo,hi=c['ci95']
        rows.append(f"{names[control]} & {label} & {100*c['difference']:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]"+r'\\')
    rows += [r'\bottomrule',r'\end{tabular}',r'\normalsize']
    (report/'generated_heldout_contrasts.tex').write_text('\n'.join(rows)+'\n')
    return True
