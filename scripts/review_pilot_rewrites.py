#!/usr/bin/env python3
"""Materialize the explicitly AI-reviewed pilot wording panel; no model calls.

These source-instruction-based corrections are a controlled diagnostic aid,
not an automatic rewriting method or independent human semantic validation.
Original model generations and their journals remain unchanged.
"""
from pathlib import Path
import argparse
import copy
import datetime
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]

CORRECTIONS = {
    '03166': {1: ('Modify this object into a bamboo design.',
                   'Conservatively preserve ambiguous design rather than narrowing it to appearance.')},
    '03167': {0: ('Create this chime using bamboo.', 'Retain this-reference binding.'),
              1: ('Construct this chime out of bamboo.', 'Retain this-reference binding.')},
    '03170': {0: ('Render the same wind chime using bamboo materials.', 'Retain explicit same-object constraint.'),
              1: ('Create a version of the same wind chime with bamboo materials.', 'Retain explicit same-object constraint.')},
    '03171': {0: ('Please modify the depicted wind chime so its components are made of bamboo.',
                   'Retain depicted-reference binding and avoid introducing each-component quantification.'),
              1: ('Please adjust the depicted wind chime so its components are crafted using bamboo.',
                   'Retain depicted-reference binding and avoid introducing all-parts quantification.')},
    '06429': {0: ('Replace the sculpted finger wave pattern in the picture with a uniform lavender buzz cut all over.',
                   'Conservative cleanup: retain original spatial scope rather than vague entire area.'),
              1: ('Substitute the sculpted finger wave pattern in the photo with a consistent lavender buzz cut all over.',
                   'Conservative cleanup: remove added intricate adjective and retain original all-over scope.')},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-panel', action='store_true',
                        help='Include the three ambiguity-preserving refinements identified by the second AI reviewer')
    args = parser.parse_args()
    corrections = copy.deepcopy(CORRECTIONS)
    if args.final_panel:
        corrections['03166'][0] = ('Transform this object into a bamboo design.',
                                   'Second-review refinement: preserve ambiguous bamboo design without inspired qualifier.')
        corrections['03168'] = {
            0: ('Transform these chimes into a bamboo design.',
                'Second-review refinement: preserve ambiguous bamboo design without inspired qualifier.'),
            1: ('Give these chimes a bamboo design.',
                'Second-review refinement: preserve ambiguous bamboo design without resemble qualifier.'),
        }
    directory = ROOT / 'results/model_pilot'
    source = directory / 'generated_rewrites_v2.jsonl'
    raw = source.read_bytes()
    source_sha = hashlib.sha256(raw).hexdigest()
    records = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    if len(records) != 12 or len({r['query_id'] for r in records}) != 12:
        raise ValueError('This reviewed diagnostic panel requires the twelve original pilot inputs')
    reviews = []
    for row in records:
        original = list(row['rewrites'])
        edits = []
        for index, (replacement, reason) in corrections.get(row['query_id'], {}).items():
            edits.append({'view_index': index+1, 'before': original[index],
                          'after': replacement, 'reason': reason})
            row['rewrites'][index] = replacement
        assert len(set([row['instruction'], *row['rewrites']])) == 3
        provenance = row['rewrite_provenance']
        assert provenance['source_instruction_sha256'] == hashlib.sha256(row['instruction'].encode()).hexdigest()
        provenance['semantic_review'] = 'AI-assisted source-instruction review for controlled diagnostic'
        provenance['construction'] = 'frozen-model generation followed by documented AI-assisted review/correction'
        provenance['post_edit'] = {
            'source_file': str(source.relative_to(ROOT)), 'source_file_sha256': source_sha,
            'source_model_rewrites': original,
            'source_instruction_sha256': hashlib.sha256(row['instruction'].encode()).hexdigest(),
            'reviewer': 'AI research assistant; project context available; not independent human validation',
            'edits': edits,
            'benchmark_wordings_substituted': False,
            'candidate_labels_changed': False,
        }
        reviews.append({'query_id': row['query_id'], 'instruction': row['instruction'],
                        'source_model_rewrites': original, 'scored_rewrites': row['rewrites'],
                        'edits': edits, 'passed_for_controlled_diagnostic': True})
    output = directory / ('reviewed_rewrites_final.jsonl' if args.final_panel else 'reviewed_rewrites.jsonl')
    output.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in records))
    result = {
        'reviewed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'reviewer': 'AI research assistant, not independent group/human certification',
        'scope': 'controlled reviewed-paraphrase allocation diagnostic; not fully automatic end-to-end CIR',
        'source_generation_file': str(source.relative_to(ROOT)),
        'source_generation_sha256': source_sha,
        'scored_rewrite_file': str(output.relative_to(ROOT)),
        'source_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'inputs_reviewed': len(records), 'rewrites_reviewed': len(records)*2,
        'rewrites_edited': sum(len(x['edits']) for x in reviews),
        'passed_for_diagnostic_scoring': True,
        'original_generations_preserved': True,
        'reviews': reviews,
        'limitations': ['Editor had project context; this is not a blind independent equivalence annotation.',
                        'Manual review/correction effort is outside the automatic deployment pipeline.',
                        'No candidate relevance labels or retrieved rankings were modified.',
                        'The unfiltered model-only panel is scored separately as a quality ablation.'],
    }
    review_path = directory / ('rewrite_review_final.json' if args.final_panel else 'rewrite_review.json')
    review_path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({k: result[k] for k in ('scope','inputs_reviewed','rewrites_reviewed','rewrites_edited','passed_for_diagnostic_scoring')}, indent=2))


if __name__ == '__main__':
    main()
