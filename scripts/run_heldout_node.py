#!/usr/bin/env python3
"""Run four frozen per-GPU collection workers on one of two allocated nodes."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
SCRATCH=Path('/leonardo_scratch/large/userexternal/aaksoy00/ee586')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['generate','score']);args=p.parse_args()
    os.chdir(ROOT)
    protocol_path=ROOT/'results/heldout_full/protocol.json'
    digest=hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    if digest!=(protocol_path.with_suffix('.sha256').read_text().split()[0]):raise ValueError('Frozen protocol sidecar mismatch')
    protocol=json.loads(protocol_path.read_text())
    for rel,expected in protocol['frozen_files'].items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=expected:raise ValueError('Frozen source changed: '+rel)
    plan=json.loads((ROOT/'results/heldout_full/shards/shards.json').read_text())
    if plan['protocol']!={'path':str(protocol_path.resolve()),'sha256':digest}:raise ValueError('Shard plan uses a different protocol')
    if args.stage=='score':
        subprocess.run([sys.executable,'scripts/curate_heldout_rewrites.py','--verify-closed'],check=True)
    node=int(os.environ.get('SLURM_PROCID','0'))
    if node not in (0,1):raise ValueError('Expected exactly two node workers')
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(devices)!=4 or any(not x for x in devices):raise ValueError('Expected four allocated GPUs per node')
    jobs=[];logs=ROOT/'results/heldout_full/logs';logs.mkdir(exist_ok=True)
    for local,device in enumerate(devices):
        idx=node*4+local;shard=ROOT/f'results/heldout_full/shards/shard_{idx}'
        inp=shard/('inputs.jsonl' if args.stage=='generate' else 'reviewed_rewrites.jsonl')
        out=shard/('generated_rewrites.jsonl' if args.stage=='generate' else 'model_scores.jsonl')
        cmd=[sys.executable,'-u','scripts/run_local_verifier.py','--inputs',str(inp),'--output',str(out),
             '--model-path',str(SCRATCH/'models/qwen2.5-vl-7b'),'--revision',protocol['common_score_profile']['model_revision'],
             '--seed',str(protocol['seed']),'--batch-size','2','--min-pixels','200704','--max-pixels','401408']
        if args.stage=='generate':cmd+=['--rewrite-system-file','prompts/rewrites_v2.txt','--generate-rewrites','--max-new-tokens','160']
        tag=f"{args.stage}-{idx}-{os.environ.get('SLURM_JOB_ID','local')}"
        stdout=(logs/(tag+'.out')).open('a');stderr=(logs/(tag+'.err')).open('a')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,OMP_NUM_THREADS='8')
        jobs.append((subprocess.Popen(cmd,env=env,stdout=stdout,stderr=stderr),stdout,stderr))
    failed=False
    for child,stdout,stderr in jobs:
        failed=bool(child.wait()) or failed;stdout.close();stderr.close()
    if failed:raise SystemExit(1)

if __name__=='__main__':main()
