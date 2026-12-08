"""Operational resume safeguards on temporary metadata fixtures; no model calls."""
import contextlib,io,json,os,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import resume_heldout_shard as resume


def fixture(root,complete=True):
    inp=root/'inputs.jsonl';inp.write_text(json.dumps({'query_id':'synthetic_q','candidate_ids':[f'c{i}' for i in range(20)]})+'\n')
    reviewed=root/'reviewed.jsonl';reviewed.write_bytes(inp.read_bytes())
    score=root/'scores.jsonl'
    cfg={'input_sha256':resume.sha(reviewed),'mode':'score','model_id':'synthetic',
         'model_revision':'a'*40,'model_path':'/synthetic/model','system_prompt':'synthetic prompt',
         'dtype':'bfloat16','attention_implementation':'sdpa','min_pixels':200704,'max_pixels':401408,
         'seed':586,'batch_size':2,'script_sha256':'s'*64,'model_files':{},'packages':{'synthetic':'test'}}
    runtime={'torch':'synthetic','transformers':'synthetic','cuda':'synthetic','cudnn':1,'gpu_name':'synthetic_no_GPU'}
    fp=resume.fingerprint(cfg)
    provenance={'slurm_job_id':'123','configuration':cfg,'run_fingerprint':fp,'runtime':runtime}
    score.with_suffix('.jsonl.provenance.json').write_text(json.dumps(provenance)+'\n')
    rows=[{'query_id':'synthetic_q','candidate_id':f'c{i}','view_index':v,'run_fingerprint':fp} for i in range(20) for v in range(3)]
    saved=rows if complete else rows[:-1]
    score.with_suffix('.jsonl.judgments.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in saved))
    score.with_suffix('.jsonl.batches.jsonl').write_text('{"synthetic_batch_metadata": true}\n')
    score.with_suffix('.jsonl.summary.json').write_text(json.dumps({'successful_judgments':len(saved)})+'\n')
    cache=[{'query_id':'synthetic_q','run_fingerprint':fp,'scores':[[.5,.5,.5]]*20}] if complete else []
    score.write_text(''.join(json.dumps(r)+'\n' for r in cache))
    entry={'shard_id':0,'model_scores':str(score),'inputs':str(inp),'reviewed_rewrites':str(reviewed),'query_ids':['synthetic_q']}
    protocol={'common_score_profile':{k:cfg[k] for k in resume.SCORE_PROFILE_FIELDS},'common_runtime_profile':runtime}
    return entry,protocol,rows


class ResumeGuards(unittest.TestCase):
    def test_live_job_is_rejected_before_accounting_or_model_actions(self):
        calls=[]
        def run(cmd,**kwargs):
            calls.append(cmd);return SimpleNamespace(returncode=0,stdout='123|COMPLETING\n',stderr='')
        with self.assertRaisesRegex(ValueError,'still live'):
            resume.require_terminal_job('123',run)
        self.assertEqual(len(calls),1)

    def test_nonterminal_or_unknown_accounting_is_rejected(self):
        for state in ('PENDING','RUNNING',''):
            def run(cmd,**kwargs):
                out='' if cmd[0]=='squeue' else (f'123|{state}|00:01|0:0|Unknown\n' if state else '')
                return SimpleNamespace(returncode=0,stdout=out,stderr='')
            with self.subTest(state=state),self.assertRaisesRegex(ValueError,'terminal'):
                resume.require_terminal_job('123',run)

    def test_terminal_completed_cache_is_recognized_without_model_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);entry,protocol,_=fixture(root)
            data=resume.inspect_metadata(entry,protocol,'123')
            self.assertTrue(data['complete']);self.assertEqual(data['missing_judgments'],0)
            self.assertEqual(data['saved_unique_judgments'],60)
            self.assertEqual(data['cached_inputs'],1)
            (root/'shards').mkdir()
            (root/'shards/shards.json').write_text(json.dumps({'shards':[entry]}))
            previous=Path.cwd()
            try:
                with mock.patch.object(resume,'ROOT',root),mock.patch.object(resume,'BASE',root),\
                     mock.patch.object(resume,'load_protocol',return_value=(protocol,{})),\
                     mock.patch.object(resume,'verify_closed',return_value={}),\
                     mock.patch.object(resume,'require_terminal_job',return_value={'state':'COMPLETED'}),\
                     mock.patch.object(resume,'archive_prior') as archive,\
                     mock.patch.object(resume.subprocess,'run') as model,\
                     mock.patch.dict(os.environ,{'SLURM_JOB_ID':'456','CUDA_VISIBLE_DEVICES':'0'}),\
                     mock.patch.object(sys,'argv',['resume','0','--after-job','123']),\
                     contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(resume.main(),0)
                    model.assert_not_called();archive.assert_not_called()
            finally:os.chdir(previous)

    def test_duplicate_keys_and_different_prior_job_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            entry,protocol,rows=fixture(Path(temporary))
            with self.assertRaisesRegex(ValueError,'different prior job'):
                resume.inspect_metadata(entry,protocol,'999')
            journal=Path(entry['model_scores']).with_suffix('.jsonl.judgments.jsonl')
            with journal.open('a') as f:f.write(json.dumps(rows[0])+'\n')
            with self.assertRaisesRegex(ValueError,'duplicate'):
                resume.inspect_metadata(entry,protocol,'123')

    def test_archive_keeps_old_state_and_prefix_proof_detects_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);entry,protocol,rows=fixture(root,complete=False)
            data=resume.inspect_metadata(entry,protocol,'123')
            self.assertFalse(data['complete']);self.assertEqual(data['missing_judgments'],1)
            dest,record=resume.archive_prior(entry,'123',{'state':'TIMEOUT'},data,base=root)
            self.assertTrue((dest/'scores.jsonl.provenance.json').exists())
            self.assertTrue((dest/'scores.jsonl.summary.json').exists())
            self.assertTrue((dest/'scores.jsonl').exists())
            journal=Path(entry['model_scores']).with_suffix('.jsonl.judgments.jsonl')
            with journal.open('a') as f:f.write(json.dumps(rows[-1])+'\n')
            resume.verify_prefixes(record['append_only_prefixes'])
            raw=journal.read_bytes();journal.write_bytes(b'X'+raw[1:])
            with self.assertRaisesRegex(ValueError,'prefix changed'):
                resume.verify_prefixes(record['append_only_prefixes'])

    def test_truncated_jsonl_is_not_silently_repaired(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'journal.jsonl';path.write_bytes(b'{"query_id":"synthetic_q"}')
            with self.assertRaisesRegex(ValueError,'trailing JSONL'):
                resume.json_rows(path)


if __name__=='__main__':unittest.main()
