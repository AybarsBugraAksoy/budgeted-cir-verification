#!/usr/bin/env python3
"""Frozen official LinCIR retrieval over the full staged release index.

Only the 129 frozen metadata-screened HELD-OUT families are queried. Encoding uses
bounded threaded image preparation and independently resumable embedding chunks.
Model weights and large embedding files stay on scratch. No jobs are submitted.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import platform
import time

ROOT=Path(__file__).resolve().parents[1]
SCRATCH=Path('/leonardo_scratch/large/userexternal/aaksoy00/ee586')
_spec=importlib.util.spec_from_file_location('official_lincir_pilot_driver',ROOT/'scripts/run_lincir_pilot.py')
_pilot=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_pilot)
SOURCES=_pilot.SOURCES
CLIP_SHA256='a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb'


def sha256(path):return _pilot.sha256(path)

def jsonl(path):
    with Path(path).open() as f:
        for line in f:
            if line.strip():yield json.loads(line)

def dump(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def fingerprint(data):
    return hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def prepare_queries(args):
    rows=[];families={}
    # Check frozen split membership; no development inputs are allowed.
    for r in jsonl(args.strict_manifest):
        if not r.get('eligible') or r.get('split')!='heldout':continue
        if r['family_size']!=6:raise ValueError('Strict held-out family is not six wordings')
        qid=r['normalized_query_id'];sig=r['reference_signature']
        row={
            'query_id':qid,'normalized_query_id':qid,'source_query_id':r['query_id'],
            'intent_id':r['intent_id'],'component_id':r['component_id'],
            'reference_group':r['component_id'],'reference_signature':sig,
            'reference_image_path':str((args.images/(sig+'.jpg')).resolve()),
            'instruction':r['instruction'],'positive_candidates':r['positive_candidates'],
            'negative_candidates':r['negative_candidates'],'split':'heldout',
            'family_size':6,'semantic_validation':'metadata-screened; full manual certification pending',
        }
        rows.append(row);families.setdefault(r['intent_id'],[]).append(qid)
    rows.sort(key=lambda r:r['query_id'])
    if not rows or any(len(v)!=6 for v in families.values()):raise ValueError('Missing complete held-out families')
    if len({r['query_id'] for r in rows})!=len(rows):raise ValueError('Duplicate held-out query IDs')
    args.queries.parent.mkdir(parents=True,exist_ok=True)
    args.queries.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    summary={'n_queries':len(rows),'n_intents':len(families),
             'n_components':len({r['component_id'] for r in rows}),
             'strict_manifest_sha256':sha256(args.strict_manifest),
             'queries_sha256':sha256(args.queries),'split':'heldout',
             'heldout_inputs_used':True,'development_inputs_used':False,'image_root':str(args.images),
             'family_ids':sorted(families),'query_ids':[r['query_id'] for r in rows]}
    dump(args.queries.with_suffix('.summary.json'),summary)
    print(json.dumps(summary,indent=2),flush=True)


def load_queries(path):
    rows=list(jsonl(path));families={}
    if not rows:raise ValueError('No held-out queries')
    for q in rows:
        if q['split']!='heldout':raise ValueError('Full driver accepts held-out inputs only')
        families.setdefault(q['intent_id'],[]).append(q)
    if any(len(v)!=6 for v in families.values()):raise ValueError('Require complete six-wording families')
    if len({r['query_id'] for r in rows})!=len(rows):raise ValueError('Duplicate query IDs')
    return rows,families


def load_gallery(path):
    rows=[];failed=[]
    for r in jsonl(path):
        sig=r.get('signature',r.get('sig'))
        if not r.get('decoded'):
            failed.append({'signature':sig,'error':r.get('error'),'http_status':r.get('http_status')});continue
        if not sig or not r.get('sha256'):raise ValueError('Decoded gallery entry lacks signature/hash')
        p=Path(r['image_path'])
        if not p.is_absolute():p=ROOT/p
        rows.append({'signature':sig,'image_path':str(p),'sha256':r['sha256']})
    rows.sort(key=lambda r:r['signature'])
    if len(rows)<21 or len({r['signature'] for r in rows})!=len(rows):raise ValueError('Invalid gallery identity alignment')
    all_ids=[r['signature'] for r in rows]+[r['signature'] for r in failed]
    if len(set(all_ids))!=len(all_ids):raise ValueError('Duplicate attempted gallery signatures')
    return rows,failed


def chunks(sequence,size):
    for i in range(0,len(sequence),size):yield i,sequence[i:i+size]


def threaded_batches(executor,items,prepare,batch_size,prefetch):
    """At most prefetch batches plus the yielded batch exist as CPU tensors."""
    iterator=iter(chunks(items,batch_size));pending=[]
    def add():
        try:start,part=next(iterator)
        except StopIteration:return False
        pending.append((start,[executor.submit(prepare,item) for item in part]));return True
    for _ in range(prefetch):
        if not add():break
    while pending:
        start,futures=pending.pop(0)
        result=[f.result() for f in futures]
        add()
        yield start,result


def run(args):
    validate_protocol(args)
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from PIL import Image
    from transformers import CLIPImageProcessor,CLIPTokenizer,CLIPVisionModelWithProjection,CLIPTextModelWithProjection
    if not args.device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('Launch in an allocated CUDA GPU job')
    torch.manual_seed(0);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dtype={'float16':torch.float16,'float32':torch.float32,'bfloat16':torch.bfloat16}[args.dtype]
    free,total=torch.cuda.mem_get_info(args.device)
    if free<4*(1<<30):raise RuntimeError('At least 4 GiB free GPU memory is required; use an exclusive allocation')
    if args.max_vram_gib>0:
        torch.cuda.set_per_process_memory_fraction(min(args.max_vram_gib*(1<<30)/total,1.0),args.device)
    args.output.mkdir(parents=True,exist_ok=True);args.cache_dir.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();queries,families=load_queries(args.queries);gallery,failed_gallery=load_gallery(args.gallery)
    names=[r['signature'] for r in gallery];by_sig={r['signature']:r for r in gallery};gallery_set=set(names)
    attempted=gallery_set|{r['signature'] for r in failed_gallery}
    official_index=set(args.index_signatures.read_text().splitlines())
    full_release_scope=attempted==official_index
    if not full_release_scope and not args.allow_restricted_smoke:
        raise ValueError('Manifest must attempt every pinned release-index signature; use --allow-restricted-smoke only for a labeled integration check')
    for q in queries:
        if q['reference_signature'] not in by_sig:raise ValueError(f'Development reference unavailable: {q["query_id"]}')
    clip_hash=sha256(args.clip_path/'model.safetensors');phi_hash=sha256(args.phi_path)
    if clip_hash!=CLIP_SHA256 or phi_hash!=SOURCES['phi']['sha256']:raise ValueError('Official CLIP/Phi asset checksum mismatch')
    Phi,encode_pseudo,repo_commit,compatibility=_pilot.official_symbols(args.lincir_repo,torch,transformers)
    processor=CLIPImageProcessor(crop_size={'height':224,'width':224},do_center_crop=True,
        do_convert_rgb=True,do_normalize=True,do_rescale=True,do_resize=True,
        image_mean=[.48145466,.4578275,.40821073],image_std=[.26862954,.26130258,.27577711],
        resample=3,size={'shortest_edge':224})
    encoding_profile={'clip':SOURCES['clip'],'clip_sha256':clip_hash,'processor':processor.to_dict(),
                      'dtype':args.dtype,'torch':torch.__version__,'transformers':transformers.__version__,
                      'normalized_output':'float32_l2','tf32':False}
    encoding_key=fingerprint(encoding_profile)
    sequence=[(r['signature'],r['sha256']) for r in gallery];gallery_key=fingerprint(sequence)
    plan={'encoding_key':encoding_key,'gallery_key':gallery_key,'n_images':len(gallery),
          'embedding_dimension':768,'embedding_dtype':'float32','chunk_size':args.chunk_size,
          'image_workers':args.image_workers,'batch_size':args.batch_size,'prefetch_batches':args.prefetch_batches,
          'bounded_prefetch_tensor_bytes':(args.prefetch_batches+1)*args.batch_size*3*224*224*4,
          'matrix_bytes':len(gallery)*768*4,'image_hash_validation':'actual file bytes checked during initial encoding',
          'chunk_reuse':'pinned source hash sequence and saved chunk hash; source bytes need not be re-read',
          'gallery_manifest_sha256':sha256(args.gallery),'encoding_profile':encoding_profile}
    dump(args.cache_dir/'embedding_plan.json',plan);dump(args.output/'embedding_plan.json',plan)
    print('Full-release gallery encoding plan '+json.dumps({k:plan[k] for k in ['n_images','chunk_size','image_workers','batch_size','matrix_bytes','bounded_prefetch_tensor_bytes']}),flush=True)
    print('Loading official CLIP ViT-L and LinCIR Phi',flush=True)
    vision=CLIPVisionModelWithProjection.from_pretrained(str(args.clip_path),local_files_only=True,
           torch_dtype=dtype,attn_implementation='eager').to(args.device).eval()
    text=CLIPTextModelWithProjection.from_pretrained(str(args.clip_path),local_files_only=True,
           torch_dtype=dtype,attn_implementation='eager').to(args.device).eval()
    tokenizer=CLIPTokenizer.from_pretrained(str(args.tokenizer_path),local_files_only=True)
    tokenizer.add_special_tokens({'additional_special_tokens':['[$]']})
    if tokenizer.encode('$',add_special_tokens=False)!=[259] or tokenizer.encode('[$]',add_special_tokens=False)!=[49408] or tokenizer.eos_token_id!=49407 or tokenizer.model_max_length!=77:
        raise ValueError('Official tokenizer marker/EOS/context assumptions failed')
    phi=Phi(input_dim=text.config.projection_dim,hidden_dim=text.config.projection_dim*4,
            output_dim=text.config.hidden_size,dropout=0.).to(args.device,dtype=dtype).eval()
    phi.load_state_dict(torch.load(args.phi_path,map_location='cpu',weights_only=True)['Phi'],strict=True)
    for model in [vision,text,phi]:
        for parameter in model.parameters():parameter.requires_grad_(False)
    torch.cuda.reset_peak_memory_stats(args.device)
    def tokens_for(q):
        caption=f'a photo of $ that {q["instruction"]}'
        tokens=tokenizer(caption,return_tensors='pt',padding='max_length',truncation=True,max_length=77)['input_ids'].to(args.device)
        if int((tokens==259).sum())!=1 or int(tokens.max())>=49408:raise ValueError(f'Invalid pseudo-token marker for {q["query_id"]}')
        return caption,tokens
    def prepare_image(r):
        try:
            raw=Path(r['image_path']).read_bytes();actual=hashlib.sha256(raw).hexdigest()
            if actual!=r['sha256']:raise ValueError('Image bytes differ from staged source hash')
            with Image.open(io.BytesIO(raw)) as im:rgb=im.convert('RGB')
            return processor(images=rgb,return_tensors='pt')['pixel_values'][0]
        except Exception as e:
            # Fail visibly; never change the effective gallery silently mid-run.
            with (args.output/'encoding_failures.jsonl').open('a') as f:
                f.write(json.dumps({'signature':r['signature'],'image_path':r['image_path'],'error':str(e)})+'\n')
            raise
    with torch.inference_mode():
        _,test_tokens=tokens_for(queries[0])
        ordinary=text.text_model.embeddings.token_embedding(torch.tensor([259],device=args.device))
        native=text(input_ids=test_tokens).text_embeds.float();injected=encode_pseudo(text,test_tokens,ordinary).float()
        cosine=float(F.cosine_similarity(native,injected,dim=-1)[0]);max_abs=float((native-injected).abs().max())
        compatibility_validation={'cosine_similarity':cosine,'max_absolute_difference':max_abs,'passed':cosine>.99999}
        if not compatibility_validation['passed']:raise ValueError('Native CLIP/pseudo-token numerical self-check failed')
        print('Full-checkpoint pseudo-token self-check '+json.dumps(compatibility_validation),flush=True)
        model_setup_seconds=time.monotonic()-started
        chunk_root=args.cache_dir/'chunks';chunk_root.mkdir(parents=True,exist_ok=True)
        matrix_path=args.cache_dir/'gallery_embeddings.npy'
        matrix=np.lib.format.open_memmap(matrix_path,mode='w+',dtype=np.float32,shape=(len(gallery),768))
        encoded=0;reused=0;chunk_records=[];encoding_started=time.monotonic()
        with ThreadPoolExecutor(max_workers=args.image_workers) as executor:
            for start,part in chunks(gallery,args.chunk_size):
                chunk_key=fingerprint({'encoding_key':encoding_key,'images':[(r['signature'],r['sha256']) for r in part]})
                stem=f'{start:06d}_{len(part):04d}_{chunk_key[:16]}'
                chunk_path=chunk_root/(stem+'.npz');meta_path=chunk_root/(stem+'.json')
                reusable=False
                if chunk_path.is_file() and meta_path.is_file():
                    meta=json.loads(meta_path.read_text())
                    reusable=meta.get('fingerprint')==chunk_key and meta.get('sha256')==sha256(chunk_path)
                if reusable:
                    saved=np.load(chunk_path,allow_pickle=False)
                    if saved['signatures'].tolist()!=[r['signature'] for r in part]:raise ValueError('Chunk identity alignment failed')
                    embeddings=saved['embeddings'];reused+=len(part)
                else:
                    features=[]
                    for _,tensors in threaded_batches(executor,part,prepare_image,args.batch_size,args.prefetch_batches):
                        pixels=torch.stack(tensors).to(args.device,dtype=dtype)
                        raw_features=vision(pixel_values=pixels).image_embeds
                        features.append(F.normalize(raw_features.float(),dim=-1).cpu().numpy())
                    embeddings=np.concatenate(features,axis=0);encoded+=len(part)
                    temp=chunk_path.with_name(chunk_path.name+'.partial')
                    with temp.open('wb') as f:np.savez(f,signatures=np.array([r['signature'] for r in part]),embeddings=embeddings)
                    temp.replace(chunk_path)
                    dump(meta_path,{'fingerprint':chunk_key,'encoding_key':encoding_key,'start':start,'n_images':len(part),'sha256':sha256(chunk_path),'source_images':[(r['signature'],r['sha256']) for r in part]})
                if embeddings.shape!=(len(part),768) or not np.isfinite(embeddings).all():raise ValueError('Invalid chunk embeddings')
                if not np.allclose(np.linalg.norm(embeddings,axis=1),1.,atol=1e-4):raise ValueError('Chunk embeddings are not unit normalized')
                matrix[start:start+len(part)]=embeddings;matrix.flush()
                chunk_records.append({'start':start,'n_images':len(part),'path':str(chunk_path),'sha256':sha256(chunk_path),'reused':reusable})
                progress={'done':start+len(part),'total':len(gallery),'newly_encoded':encoded,'reused':reused,'elapsed_seconds':time.monotonic()-encoding_started}
                dump(args.output/'encoding_progress.json',progress);print('Gallery progress '+json.dumps(progress),flush=True)
        matrix.flush();encoding_seconds=time.monotonic()-encoding_started
        (args.cache_dir/'gallery_signatures.txt').write_text('\n'.join(names)+'\n')
        matrix_hash=sha256(matrix_path)
        dump(args.cache_dir/'gallery_embeddings.meta.json',dict(plan,matrix_sha256=matrix_hash,chunks=chunk_records,complete=True))
        # The full 109,600 x 768 float32 gallery occupies about 321 MiB on GPU.
        gallery_tensor=torch.from_numpy(matrix).to(args.device)
        query_started=time.monotonic();pseudo={};references={}
        for q in queries:
            sig=q['reference_signature']
            if sig not in pseudo:
                pixels=prepare_image(by_sig[sig]).unsqueeze(0).to(args.device,dtype=dtype)
                pseudo[sig]=phi(vision(pixel_values=pixels).image_embeds) # unnormalized visual features
                references[sig]=by_sig[sig]['image_path']
        rankings={};records=[];vectors=[];truncated=[];missing_positive={};missing_negative={}
        for q in queries:
            caption,tokens=tokens_for(q)
            if len(tokenizer(caption,truncation=False)['input_ids'])>77:truncated.append(q['query_id'])
            vector=F.normalize(encode_pseudo(text,tokens,pseudo[q['reference_signature']]).float(),dim=-1)
            scores=(vector@gallery_tensor.T)[0].cpu().numpy()
            if not np.isfinite(scores).all():raise ValueError('Nonfinite query/gallery similarity')
            # Stable ranking without labels: lexical signature order breaks ties.
            order=np.lexsort((np.array(names),-scores))
            order=[int(i) for i in order if names[i]!=q['reference_signature']][:20]
            candidate_ids=[names[i] for i in order]
            if len(candidate_ids)!=20:raise ValueError('Incomplete top-20 output')
            rankings[q['query_id']]={'retrieved_items':candidate_ids,'cosine_scores':[float(scores[i]) for i in order]}
            missing_positive[q['query_id']]=sorted(set(q['positive_candidates'])-gallery_set)
            missing_negative[q['query_id']]=sorted(set(q['negative_candidates'])-gallery_set)
            record={
                'query_id':q['query_id'],'intent_id':q['intent_id'],'reference_group':q['component_id'],
                'reference_signature':q['reference_signature'],'reference_image':references[q['reference_signature']],
                'reference_image_path':references[q['reference_signature']],'instruction':q['instruction'],
                'candidate_ids':candidate_ids,'candidate_images':{s:by_sig[s]['image_path'] for s in candidate_ids},
                'positives':q['positive_candidates'],'negatives':q['negative_candidates'],
                'positive_candidates':q['positive_candidates'],'negative_candidates':q['negative_candidates'],
                'missing_gallery_positives':missing_positive[q['query_id']],
                'missing_gallery_negatives':missing_negative[q['query_id']],
                'retrieval_scores':[float(scores[i]) for i in order],
                'query_template':caption,'restricted_gallery':not full_release_scope,'gallery_size':len(names),'split':'heldout',
            }
            records.append(record);vectors.append(vector.cpu().numpy()[0])
        torch.cuda.synchronize(args.device);query_seconds=time.monotonic()-query_started
    dump(args.output/'retrieval.json',rankings)
    (args.output/'retrieval_manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    np.savez(args.output/'query_embeddings.npz',query_ids=np.array([r['query_id'] for r in queries]),embeddings=np.stack(vectors))
    metadata={
        'experiment':'Full released-index frozen LinCIR ViT-L HELD-OUT retrieval',
        'split':'heldout','protocol_path':str(args.protocol.resolve()),'protocol_sha256':sha256(args.protocol),
        'script_sha256':sha256(Path(__file__)),
        'full_release_index_scope':full_release_scope,'restricted_gallery':not full_release_scope,'heldout_inputs_used':True,'development_inputs_used':False,
        'n_queries':len(queries),'n_intents':len(families),'n_components':len({q['component_id'] for q in queries}),
        'n_gallery_images':len(gallery),'n_failed_gallery_downloads':len(failed_gallery),'failed_gallery':failed_gallery,
        'original_public_labels_preserved':True,'missing_gallery_positives':missing_positive,'missing_gallery_negatives':missing_negative,
        'sources':SOURCES,'official_repository_revision':repo_commit,'compatibility_adaptations':compatibility,
        'compatibility_validation':compatibility_validation,'query_template':'a photo of $ that {instruction}',
        'reference_images_excluded_from_shortlists':True,'pseudo_token_id':259,'phi_input_normalized':False,
        'final_embeddings_normalized':True,'top_k':20,'truncated_query_ids':truncated,
        'input_hashes':{'queries':sha256(args.queries),'gallery':sha256(args.gallery),'release_index':sha256(args.index_signatures),'clip':clip_hash,'phi':phi_hash,
                        'official_models':sha256(args.lincir_repo/'models.py'),'official_pseudo_encoder':sha256(args.lincir_repo/'encode_with_pseudo_tokens.py')},
        'embedding_cache':{'path':str(args.cache_dir),'matrix_path':str(matrix_path),'matrix_sha256':matrix_hash,
                           'encoding_key':encoding_key,'gallery_key':gallery_key,'newly_encoded':encoded,'reused':reused},
        'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,
        'device':args.device,'gpu':torch.cuda.get_device_name(args.device),'dtype':args.dtype,'tf32':False,'seed':0,
        'peak_vram_bytes':torch.cuda.max_memory_allocated(args.device),'max_vram_gib_guard':args.max_vram_gib,
        'timings_seconds':{'setup_and_model_load':model_setup_seconds,'gallery_encoding':encoding_seconds,
                          'queries_and_ranking':query_seconds,'total':time.monotonic()-started},
        'limitations':['Frozen held-out evaluation conditional on released labels and AI-reviewed texts.',
                       'Metadata-screened family equivalence is not fully semantically certified.',
                       'Gallery download failures are explicit; original labels remain in denominators.'],
    }
    dump(args.output/'retrieval_run.json',metadata)
    print(json.dumps({'status':'complete','n_queries':len(queries),'n_intents':len(families),'n_gallery':len(gallery),'timings_seconds':metadata['timings_seconds'],'peak_vram_bytes':metadata['peak_vram_bytes']},indent=2),flush=True)


def validate_protocol(args):
    protocol=json.loads(args.protocol.read_text())
    if protocol['split']!='heldout' or protocol['expected_inputs']!=774 or protocol['expected_intents']!=129 or protocol['expected_reference_components']!=123:
        raise ValueError('Protocol is not the complete frozen held-out panel')
    for path,key in [(args.queries,'expected_queries_sha256'),(args.strict_manifest,'strict_manifest_sha256'),(args.index_signatures,'release_index_sha256')]:
        if sha256(path)!=protocol[key]:raise ValueError('Frozen held-out source changed: '+str(path))
    for relative,expected in protocol['frozen_files'].items():
        if sha256(ROOT/relative)!=expected:raise ValueError('Frozen protocol implementation changed: '+relative)
    queries,families=load_queries(args.queries)
    if len(queries)!=774 or len(families)!=129 or len({q['component_id'] for q in queries})!=123:
        raise ValueError('Unexpected held-out panel coverage')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare-queries-only',action='store_true')
    p.add_argument('--protocol',type=Path,default=ROOT/'results/heldout_full/protocol.json')
    p.add_argument('--strict-manifest',type=Path,default=ROOT/'results/data_audit/strict_manifest.jsonl')
    p.add_argument('--queries',type=Path,default=ROOT/'results/heldout_full/queries.jsonl')
    p.add_argument('--gallery',type=Path,default=ROOT/'results/full_gallery/full_gallery_manifest.jsonl')
    p.add_argument('--images',type=Path,default=SCRATCH/'full_gallery/images')
    p.add_argument('--index-signatures',type=Path,default=ROOT/'external/pinpoint-dataset/index_signatures.txt')
    p.add_argument('--allow-restricted-smoke',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'results/heldout_full/lincir')
    p.add_argument('--cache-dir',type=Path,default=SCRATCH/'heldout_full/lincir')
    p.add_argument('--lincir-repo',type=Path,default=ROOT/'external/lincir')
    p.add_argument('--clip-path',type=Path,default=SCRATCH/'models/lincir_clip')
    p.add_argument('--phi-path',type=Path,default=SCRATCH/'models/lincir_phi/lincir_large.pt')
    p.add_argument('--tokenizer-path',type=Path,default=SCRATCH/'models/lincir_tokenizer/tokenizer_2')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--dtype',choices=['float16','float32','bfloat16'],default='float16')
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--chunk-size',type=int,default=4096)
    p.add_argument('--image-workers',type=int,default=8)
    p.add_argument('--prefetch-batches',type=int,default=2)
    p.add_argument('--max-vram-gib',type=float,default=16.)
    args=p.parse_args()
    if min(args.batch_size,args.chunk_size,args.image_workers,args.prefetch_batches)<1:raise ValueError('Positive sizes required')
    if args.prepare_queries_only:prepare_queries(args)
    else:run(args)

if __name__=='__main__':main()
