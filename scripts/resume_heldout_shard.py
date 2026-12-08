#!/usr/bin/env python3
"""Resume one terminal-job shard with frozen settings and archived prior state.

This operational helper never inspects relevance probabilities or alters the
frozen collector. --check-only is read-only and never starts a model.
"""
from __future__ import annotations
import argparse,datetime,fcntl,hashlib,json,os,re,shutil,subprocess,sys
from pathlib import Path
from curate_heldout_rewrites import verify_closed
from heldout_contracts import load_protocol,require_runtime_profile
from merge_development_scores import SCORE_PROFILE_FIELDS,profile
from run_local_verifier import fingerprint

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/heldout_full'
TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_terminal_job(job,runner=None):
    job=str(job)
    if not re.fullmatch(r'[0-9]+',job):raise ValueError('A numeric prior Slurm job ID is required')
    runner=runner or subprocess.run
    env=dict(os.environ,TZ='UTC')
    live=runner(['squeue','--noheader','--jobs='+job,'--format=%i|%T'],capture_output=True,text=True,env=env)
    if live.returncode:raise ValueError('Cannot establish prior-job state from squeue: '+live.stderr.strip())
    if live.stdout.strip():raise ValueError('Prior job is still live in squeue; refusing concurrent resume')
    done=runner(['sacct','-X','-n','-P','-j',job,'--format=JobIDRaw,State%32,Elapsed,ExitCode,End'],capture_output=True,text=True,env=env)
    if done.returncode:raise ValueError('Cannot establish prior-job state from sacct: '+done.stderr.strip())
    records=[]
    for line in done.stdout.splitlines():
        f=line.split('|')
        if len(f)>=5 and f[0]==job:records.append(dict(job_id=job,state=f[1].split()[0].rstrip('+'),elapsed=f[2],exit_code=f[3],end_utc=f[4]))
    if not records or any(r['state'] not in TERMINAL for r in records):
        raise ValueError('Prior job has no unambiguous terminal accounting record')
    return sorted(records,key=lambda r:r['end_utc'])[-1]


def json_rows(path):
    path=Path(path)
    if not path.exists():return []
    raw=path.read_bytes()
    if raw and not raw.endswith(b'\n'):raise ValueError('Incomplete trailing JSONL line; preserve and investigate before resume: '+str(path))
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def inspect_metadata(entry,protocol,after_job):
    score=Path(entry['model_scores']);prov_path=score.with_suffix(score.suffix+'.provenance.json')
    prov=json.loads(prov_path.read_text());cfg=prov['configuration'];fp=prov['run_fingerprint']
    if str(prov.get('slurm_job_id'))!=str(after_job):raise ValueError('Current score provenance belongs to a different prior job')
    if cfg.get('mode')!='score' or cfg.get('input_sha256')!=sha(entry['reviewed_rewrites']):raise ValueError('Prior score input binding changed')
    if profile(cfg,SCORE_PROFILE_FIELDS)!=protocol['common_score_profile'] or fingerprint(cfg)!=fp:
        raise ValueError('Prior score configuration/fingerprint differs from the frozen method')
    if 'runtime' in prov:require_runtime_profile(prov['runtime'],protocol)
    expected={}
    for row in json_rows(entry['inputs']):
        qid=row['query_id']
        if qid in expected:raise ValueError('Duplicate planned query ID')
        expected[qid]={(qid,c,v) for c in row['candidate_ids'] for v in range(3)}
        if len(expected[qid])!=60:raise ValueError('Expected twenty unique planned candidates')
    if set(expected)!=set(entry['query_ids']):raise ValueError('Planned shard query coverage changed')
    planned=set().union(*expected.values());seen=set()
    for row in json_rows(score.with_suffix(score.suffix+'.judgments.jsonl')):
        # Only identity and fingerprint metadata are inspected; result is ignored.
        key=(row['query_id'],row['candidate_id'],row['view_index'])
        if row.get('run_fingerprint')!=fp or key not in planned or key in seen:
            raise ValueError('Journal contains an unintended, duplicate or incompatible judgment key')
        seen.add(key)
    cached=set()
    for row in json_rows(score):
        qid=row['query_id']
        if (row.get('run_fingerprint')!=fp or qid in cached or qid not in expected
                or 'scores' not in row or not expected[qid]<=seen):
            raise ValueError('Cache identity/count metadata disagrees with the completed journal keys')
        cached.add(qid)
    return {'run_fingerprint':fp,'planned_judgments':len(planned),'saved_unique_judgments':len(seen),
            'missing_judgments':len(planned-seen),'cached_inputs':len(cached),
            'complete':seen==planned and cached==set(expected)}


def prefix_record(path):
    path=Path(path)
    return {'path':str(path.resolve()),'existed':path.exists(),
            'bytes':path.stat().st_size if path.exists() else 0,
            'sha256':sha(path) if path.exists() else hashlib.sha256(b'').hexdigest()}


def verify_prefixes(records):
    for record in records:
        p=Path(record['path']);remaining=record['bytes'];h=hashlib.sha256()
        if not p.exists():
            if remaining:raise ValueError('An append-only source disappeared: '+str(p))
            continue
        if p.stat().st_size<remaining:raise ValueError('An append-only source was truncated: '+str(p))
        with p.open('rb') as f:
            while remaining:
                block=f.read(min(1<<20,remaining))
                if not block:raise ValueError('Cannot read original journal prefix')
                h.update(block);remaining-=len(block)
        if h.hexdigest()!=record['sha256']:raise ValueError('An original journal/batch prefix changed: '+str(p))


def archive_prior(entry,after_job,job_record,metadata,base=BASE):
    score=Path(entry['model_scores']);dest=Path(base)/'resume_archives'/str(after_job)/f"shard_{entry['shard_id']}"
    paths=[score]+[score.with_suffix(score.suffix+s) for s in ('.provenance.json','.progress.json','.summary.json','.failures.jsonl')]
    legacy=score.with_suffix('.progress.json')
    if legacy not in paths:paths.append(legacy)
    sources=[p for p in paths if p.exists()]
    snapshots=[{'source':str(p.resolve()),'archive_name':p.name,'bytes':p.stat().st_size,'sha256':sha(p)} for p in sources]
    prefixes=[prefix_record(score.with_suffix(score.suffix+s)) for s in ('.judgments.jsonl','.batches.jsonl')]
    manifest=dest/'archive_manifest.json'
    if manifest.exists():
        prior=json.loads(manifest.read_text())
        if prior['snapshots']!=snapshots or prior['append_only_prefixes']!=prefixes or prior['metadata']!=metadata:
            raise ValueError('Refusing to overwrite a different prior-state archive')
        for r in snapshots:
            if sha(dest/r['archive_name'])!=r['sha256']:raise ValueError('Prior archive content changed')
        return dest,prior
    dest.mkdir(parents=True,exist_ok=True)
    for p,r in zip(sources,snapshots):
        target=dest/r['archive_name']
        if target.exists() and sha(target)!=r['sha256']:raise ValueError('Incompatible archive file already exists')
        if not target.exists():shutil.copy2(p,target)
        if sha(target)!=r['sha256']:raise ValueError('Archive copy verification failed')
    record={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'prior_job':job_record,
            'shard_id':entry['shard_id'],'metadata':metadata,'snapshots':snapshots,'append_only_prefixes':prefixes,
            'resume_helper_sha256':sha(Path(__file__)),'note':'Journal/batch bytes are retained in place; prefix proofs verify append-only continuation. Probabilities are not inspected.'}
    manifest.write_text(json.dumps(record,indent=2)+'\n')
    verify_prefixes(prefixes)
    return dest,record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shard',type=int);parser.add_argument('--after-job',required=True)
    parser.add_argument('--check-only',action='store_true',help='Read-only terminal-state and identity/count checks; no archive or model')
    args=parser.parse_args();os.chdir(ROOT)
    job=require_terminal_job(args.after_job)
    protocol,binding=load_protocol(BASE/'protocol.json');closure=verify_closed()
    plan=json.loads((BASE/'shards/shards.json').read_text())
    entries=[s for s in plan['shards'] if s['shard_id']==args.shard]
    if len(entries)!=1:raise ValueError('Shard is outside the frozen plan')
    entry=entries[0]
    if args.check_only:
        status=inspect_metadata(entry,protocol,args.after_job)
        print(json.dumps({'status':'read_only_preflight','prior_job':job,**status},indent=2));return 0
    current=os.environ.get('SLURM_JOB_ID','')
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if not current or current==args.after_job or len(devices)!=1 or not devices[0]:
        raise ValueError('Use the single-GPU resume Slurm allocation; --check-only requires no allocation')
    lock_path=Path(entry['model_scores']).parent/'.resume.lock'
    with lock_path.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Another resume helper holds this shard lock')
        job=require_terminal_job(args.after_job)
        status=inspect_metadata(entry,protocol,args.after_job)
        if status['complete']:
            print(json.dumps({'status':'already_complete_skip_before_model_load',**status},indent=2));return 0
        archive,record=archive_prior(entry,args.after_job,job,status)
        record_path=archive/'resume_invocation.json'
        if record_path.exists():raise ValueError('This prior-state archive already has a resume invocation; inspect its job before retrying')
        profile_cfg=protocol['common_score_profile']
        if (profile_cfg['batch_size'],profile_cfg['min_pixels'],profile_cfg['max_pixels'],profile_cfg['seed'])!=(2,200704,401408,586):
            raise ValueError('Unexpected primary scoring settings')
        cmd=[sys.executable,'-u',str(ROOT/'scripts/run_local_verifier.py'),'--inputs',str(Path(entry['reviewed_rewrites']).resolve()),
             '--output',str(Path(entry['model_scores']).resolve()),'--model-path',str(Path(profile_cfg['model_path']).resolve()),
             '--revision',profile_cfg['model_revision'],'--batch-size','2','--min-pixels','200704','--max-pixels','401408','--seed','586']
        record_path.write_text(json.dumps({'job_id':current,'prior_job':args.after_job,'protocol':binding,
            'review_closure_sha256':sha(BASE/'review_closure.json'),'analysis_plan':closure['analysis_plan'],
            'initial_run_fingerprint':status['run_fingerprint'],'command':cmd,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n')
        logs=BASE/'logs';logs.mkdir(exist_ok=True)
        with (logs/f'score-{args.shard}-{current}.out').open('a') as out,(logs/f'score-{args.shard}-{current}.err').open('a') as err:
            result=subprocess.run(cmd,stdout=out,stderr=err)
        verify_prefixes(record['append_only_prefixes'])
        final=inspect_metadata(entry,protocol,current)
        if final['run_fingerprint']!=status['run_fingerprint']:raise ValueError('Collector changed the initial run fingerprint')
        outcome={'job_id':current,'returncode':result.returncode,'prefixes_unchanged':True,
                 'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**final}
        (archive/'resume_result.json').write_text(json.dumps(outcome,indent=2)+'\n');print(json.dumps(outcome,indent=2))
        if result.returncode:return result.returncode
        if not final['complete']:raise ValueError('Collector exited successfully without the complete planned cache')
    return 0

if __name__=='__main__':raise SystemExit(main())
