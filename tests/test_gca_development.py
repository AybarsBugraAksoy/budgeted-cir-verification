import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import gca_development_io as io
import run_gca_development as runner


def context(index=0):
    plan = io.controller.make_plan(f"q{index}", [f"c{i}" for i in range(44)], [.5] * 20)
    r = io.controller.expected_context(plan, "g0", "forward")
    return {**r, "instruction": "Keep the café’s count unchanged", "reference_image": "/tmp/ref.jpg",
            "candidate_images": {cid: f"/tmp/{cid}.jpg" for cid in r["candidate_order"]}}


def observation(item, offset=0):
    logits = {k: 3. - i for i, k in enumerate(io.LABELS)}
    total = sum(math.exp(v) for v in logits.values()); z = math.log(total / .99)
    grids = [[1,32,32]] * 10
    result = {"label": "A", "label_logits": logits,
        "label_logprobs": {k:v-z for k,v in logits.items()}, "full_vocab_logsumexp": z,
        "label_probabilities": {k:math.exp(v)/total for k,v in logits.items()}, "label_mass": .99,
        "label_token_ids": {k:ord(k) for k in io.LABELS}, "greedy_token_id": ord("A"),
        "greedy_logit": 3., "greedy_logprob": 3.-z, "greedy_is_allowed": True, "format_guard_passed": True,
        "image_count": 10, "image_grid_thw": grids, "spatial_merge_size": 2,
        "visual_tokens_per_image": [256]*10, "visual_tokens": 2560, "input_tokens": 3000,
        "scoring_position": "first answer token after generation prefix", "top_logprobs_truncation": False,
        "candidate_label_map": item["candidate_label_map"]}
    batch = {"context_key": list(io.key(item)), "run_fingerprint": "run", "batch_offset": offset,
        "batch_size": 1, "image_slots": 10, "image_grid_thw": grids, "spatial_merge_size": 2,
        "visual_tokens": 2560, "input_tokens": 3000, "gpu_forward_seconds": .5,
        "preprocessing_seconds": .1, "peak_memory_allocated_bytes": 1000, "peak_memory_reserved_bytes": 1200}
    return {**item, "run_fingerprint": "run", "input_fingerprint": io.frozen.fingerprint(item),
            "result": result, "batch_stats": batch}


class FullDevelopmentContracts(unittest.TestCase):
    def test_actual_full_development_canonical_panel_and_unchanged_pilot_inputs(self):
        plans, contexts = io.canonical_dataset()
        self.assertEqual((len(plans),len(contexts)),(216,1296))
        reused = set(io.read(io.PILOT/'manifest.json')['query_ids'])
        self.assertEqual([r for r in contexts if r['query_id'] in reused], io.rows(io.PILOT/'inputs.jsonl'))
        self.assertTrue(all('component_id' in p for p in plans))
        self.assertTrue(all('component_id' not in r for r in contexts))

    def test_shards_are_balanced_disjoint_and_exclude_exact_pilot(self):
        ids = [f"q{i}" for i in range(216)]; reused=ids[:12]
        shards=io.shard_queries(ids,reused)
        self.assertEqual([len(s) for s in shards],[51]*4)
        self.assertEqual(set().union(*map(set,shards)),set(ids)-set(reused))
        self.assertEqual(io.shard_queries(list(reversed(ids)),list(reversed(reused))),shards)

    def test_unicode_fingerprint_uses_actual_frozen_loader_convention(self):
        item=context();record=observation(item)
        self.assertEqual(record['input_fingerprint'],io.frozen.fingerprint(item))
        default=io.hashlib.sha256(json.dumps(item,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.assertNotEqual(default,record['input_fingerprint'])
        io.check_record(record,item,'run')

    def test_atomic_journal_recovers_derived_batch_cache_without_inventing_stats(self):
        contexts=[context(0),context(1)];records=[observation(r,i) for i,r in enumerate(contexts)]
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'scores.jsonl';journal_path=io.companion(output,'.judgments.jsonl')
            for r in records: io.frozen.append_jsonl(journal_path,r)
            journal=io.load_journal(journal_path,'run',contexts)
            runner.materialize(output,contexts,journal)
            self.assertEqual(io.rows(output),records)
            self.assertEqual(io.rows(io.companion(output,'.batches.jsonl')),[r['batch_stats'] for r in records])
            io.companion(output,'.batches.jsonl').unlink()
            runner.materialize(output,contexts,journal)
            self.assertEqual(io.rows(io.companion(output,'.batches.jsonl')),[r['batch_stats'] for r in records])

    def test_journal_rejects_partial_tail_metadata_changes_missing_stats_and_holes(self):
        contexts=[context(0),context(1)];records=[observation(r,i) for i,r in enumerate(contexts)]
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'journal.jsonl'
            bad=copy.deepcopy(records[0]);bad['instruction']='changed'
            cases=[([bad],'identity'),([records[0],records[0]],'Duplicate'),([records[1]],'prefix')]
            bad=copy.deepcopy(records[0]);bad.pop('batch_stats');cases.append(([bad],'batch statistics'))
            for values,error in cases:
                with self.subTest(error=error):
                    path.write_text(''.join(json.dumps(r)+'\n' for r in values))
                    with self.assertRaisesRegex(ValueError,error):io.load_journal(path,'run',contexts)
            path.write_text(json.dumps(records[0]))
            with self.assertRaisesRegex(ValueError,'tail'):io.load_journal(path,'run',contexts)

    def test_recomputed_run_fingerprint_cannot_hide_wrong_collector_source(self):
        cache=io.PILOT/'setwise_scores.jsonl';path=io.companion(cache,'.provenance.json')
        actual=io.read(path);wrong=copy.deepcopy(actual)
        wrong['configuration']['script_sha256']='0'*64
        wrong['run_fingerprint']=io.frozen.fingerprint(wrong['configuration'])
        original_read=io.read
        with patch.object(io,'read',side_effect=lambda p: wrong if Path(p)==path else original_read(p)):
            with self.assertRaisesRegex(ValueError,'source/input fingerprint'):
                io.audit_run(cache,[],wrong['configuration']['protocol_sha256'],actual['configuration'],{},True)

    def test_merge_requires_exact_complete_keys_and_preserves_origin_records(self):
        contexts=[{'query_id':f'q{i//6}','group_id':f'g{(i%6)//2}','order':('forward','reverse')[i%2]} for i in range(1296)]
        records=[{**r,'run_fingerprint':'pilot' if i<72 else 'new','unchanged':'café'} for i,r in enumerate(contexts)]
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'pilot.jsonl';n=Path(temp)/'new.jsonl'
            io.frozen.atomic_jsonl(p,records[:72]);io.frozen.atomic_jsonl(n,records[72:])
            sources=[(records[:72],{'origin':'pilot','cache_path':str(p),'run_fingerprint':'pilot'}),
                     (records[72:],{'origin':'new','cache_path':str(n),'run_fingerprint':'new'})]
            merged,origins=io.merge_records(sources,contexts)
            self.assertEqual(merged,records)
            self.assertEqual(sum(o['origin']=='pilot' for o in origins),72)
            self.assertEqual(origins[0]['record_sha256'],io.frozen.fingerprint(records[0]))
            with self.assertRaisesRegex(ValueError,'Duplicate'):io.merge_records(sources+sources[:1],contexts)
            with self.assertRaisesRegex(ValueError,'1296'):io.merge_records(sources[:1],contexts)


if __name__=='__main__': unittest.main()
