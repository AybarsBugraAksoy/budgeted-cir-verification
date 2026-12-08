#!/usr/bin/env python3
"""Run frozen official LinCIR ViT-L on a small, explicitly restricted gallery.

No Slurm submission or GPU allocation occurs here. The caller must provide an
allocated GPU and the pinned local models. This pilot is not full-gallery CIR.
The official Phi and HF pseudo-token functions are loaded from external/lincir;
no model architecture or trained weights are approximated. A version-specific
return-container keyword adapter preserves the upstream encoding computation.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
SCRATCH_MODELS = Path('/leonardo_scratch/large/userexternal/aaksoy00/ee586/models')
SOURCES = {
    'lincir_repository': {'url':'https://github.com/navervision/lincir',
                          'revision':'1dec42d118da816be2a43fd43cc0746e05f63881'},
    'clip': {'repo':'openai/clip-vit-large-patch14',
             'revision':'32bd64288804d66eefd0ccbe215aa642df71cc41'},
    'phi': {'repo':'navervision/zeroshot-cir-models',
            'revision':'5118df4683de6efa09f8e5336d86ca626ed21c44',
            'file':'lincir_large.pt',
            'sha256':'5ba98d52db7a5e9a78f9ba7436991235477b89544caf246e4659642bf9b409bd'},
    'tokenizer': {'repo':'stabilityai/stable-diffusion-xl-base-1.0',
                  'revision':'462165984030d82259a11f4367a4eed129e94a7b',
                  'subfolder':'tokenizer_2'},
}

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

def resolve_image(source):
    p=Path(source)
    if not p.is_absolute():p=ROOT/p
    if not p.is_file():raise FileNotFoundError(p)
    return p.resolve()

def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def official_symbols(repo,torch,transformers):
    """Use exact official definitions, avoiding unrelated OpenAI-CLIP imports.

    The upstream file also contains a different OpenAI-CLIP encoder whose import
    is unnecessary for its Hugging Face implementation. AST selection loads the
    two HF function definitions with their original source locations. The only
    supported adaptation removes the obsolete return_dict=False keyword when
    the installed CLIPEncoder no longer accepts it; output[0] is unchanged.
    """
    repo=Path(repo)
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if commit!=SOURCES['lincir_repository']['revision']:
        raise ValueError(f'Unexpected official repository revision: {commit}')
    model_spec=importlib.util.spec_from_file_location('official_lincir_models',repo/'models.py')
    module=importlib.util.module_from_spec(model_spec);model_spec.loader.exec_module(module)
    path=repo/'encode_with_pseudo_tokens.py'; tree=ast.parse(path.read_text(),filename=str(path))
    names={'_make_causal_mask','encode_with_pseudo_tokens_HF'}
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in functions}!=names:raise ValueError('Official HF encoding functions missing')
    adaptations=[]
    from transformers.models.clip.modeling_clip import CLIPEncoder
    if 'return_dict' not in inspect.signature(CLIPEncoder.forward).parameters:
        changed=0
        for node in ast.walk(functions[1] if functions[1].name=='encode_with_pseudo_tokens_HF' else functions[0]):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='encoder':
                keywords=[k for k in node.keywords if k.arg!='return_dict']
                changed+=len(node.keywords)-len(keywords);node.keywords=keywords
        if changed!=1:raise ValueError('Unexpected upstream encoder return_dict call shape')
        adaptations.append('Removed unsupported return_dict=False keyword from official CLIPEncoder call; BaseModelOutput[0] preserves last_hidden_state')
    selected=ast.Module(body=functions,type_ignores=[])
    namespace={'torch':torch,'CLIPTextModelWithProjection':transformers.CLIPTextModelWithProjection}
    exec(compile(selected,str(path),'exec'),namespace)
    return module.Phi,namespace['encode_with_pseudo_tokens_HF'],commit,adaptations

def run(args):
    # Heavy dependencies are imported only by actual inference, not --help.
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPTokenizer, CLIPVisionModelWithProjection, CLIPTextModelWithProjection
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: launch this script inside a GPU allocation')
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    dtype={'float32':torch.float32,'float16':torch.float16,'bfloat16':torch.bfloat16}[args.dtype]
    if args.device=='cpu' and dtype!=torch.float32:raise ValueError('Use float32 for a CPU diagnostic')
    args.output.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    Phi,encode_pseudo,repo_commit,compatibility=official_symbols(args.lincir_repo,torch,transformers)
    queries=jsonl(args.queries)
    if not queries:raise ValueError('Empty pilot query manifest')
    groups={}
    query_ids=[]
    for q in queries:
        qid=q.get('normalized_query_id') or q.get('query_id');q['query_id']=qid;query_ids.append(qid)
        if not isinstance(qid,str) or not qid:raise ValueError('Missing query ID')
        if q.get('split','development') not in {'dev','development'}:raise ValueError('Pilot accepts development inputs only')
        groups.setdefault(q['intent_id'],[]).append(q)
    if len(set(query_ids))!=len(query_ids):raise ValueError('Duplicate pilot query IDs')
    if not args.allow_incomplete_families:
        for group,rows in groups.items():
            if len(rows)!=6:raise ValueError(f'Pilot needs all six incoming wordings for {group}')
    gallery=[];decoded_failures=[]
    for item in jsonl(args.gallery):
        if item.get('decoded',True) is not True:
            decoded_failures.append(item.get('signature',item.get('sig')));continue
        sig=item.get('signature',item.get('sig'))
        if not isinstance(sig,str) or not sig:raise ValueError('Gallery signature missing')
        p=resolve_image(item['image_path'])
        actual=sha256(p)
        if item.get('sha256') and item['sha256']!=actual:raise ValueError(f'Image hash differs from manifest: {sig}')
        gallery.append({'signature':sig,'image_path':str(p),'sha256':actual})
    gallery.sort(key=lambda x:x['signature'])
    names=[x['signature'] for x in gallery]
    if len(names)<args.top_k+1 or len(set(names))!=len(names):raise ValueError('Gallery too small or has duplicate signatures')
    gallery_set=set(names);path_by_sig={x['signature']:x['image_path'] for x in gallery}
    missing_positives={}
    for q in queries:
        missing=set(q['positive_candidates'])-gallery_set
        if missing:missing_positives[q['query_id']]=sorted(missing)
        if not (set(q['positive_candidates'])&gallery_set)-{q['reference_signature']}:
            raise ValueError(f'No eligible positives in restricted gallery for {q["query_id"]}')
    if missing_positives and not args.allow_missing_gallery_positives:
        raise ValueError('Known positives missing from pilot gallery; inspect data or explicitly use --allow-missing-gallery-positives')
    if sha256(args.phi_path)!=SOURCES['phi']['sha256']:raise ValueError('Official LinCIR Phi checksum mismatch')
    # Exact processor settings from the pinned official models.py.
    processor=CLIPImageProcessor(crop_size={'height':224,'width':224},do_center_crop=True,
        do_convert_rgb=True,do_normalize=True,do_rescale=True,do_resize=True,
        image_mean=[.48145466,.4578275,.40821073],image_std=[.26862954,.26130258,.27577711],
        resample=3,size={'shortest_edge':224})
    print('Loading official matching CLIP ViT-L image/text encoders',flush=True)
    vision=CLIPVisionModelWithProjection.from_pretrained(str(args.clip_path),local_files_only=True,
                torch_dtype=dtype,attn_implementation='eager').to(args.device).eval()
    text=CLIPTextModelWithProjection.from_pretrained(str(args.clip_path),local_files_only=True,
                torch_dtype=dtype,attn_implementation='eager').to(args.device).eval()
    tokenizer=CLIPTokenizer.from_pretrained(str(args.tokenizer_path),local_files_only=True)
    tokenizer.add_special_tokens({'additional_special_tokens':['[$]']})
    if tokenizer.encode('$',add_special_tokens=False)!=[259]:raise ValueError('Official $ placeholder token259 changed')
    if tokenizer.encode('[$]',add_special_tokens=False)!=[49408]:raise ValueError('Official special placeholder token49408 changed')
    if tokenizer.eos_token_id!=49407 or tokenizer.model_max_length!=77:
        raise ValueError('CLIP tokenizer EOS or context length differs from official assumptions')
    phi=Phi(input_dim=text.config.projection_dim,hidden_dim=text.config.projection_dim*4,
            output_dim=text.config.hidden_size,dropout=0.0).to(args.device,dtype=dtype).eval()
    checkpoint=torch.load(args.phi_path,map_location='cpu',weights_only=True)
    phi.load_state_dict(checkpoint['Phi'],strict=True)
    for model in [vision,text,phi]:
        for parameter in model.parameters():parameter.requires_grad_(False)
    if args.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats(args.device)
    model_load_seconds=time.monotonic()-start
    fingerprint_data={'gallery':gallery,'clip':SOURCES['clip'],'processor':processor.to_dict(),
                      'dtype':args.dtype,'torch':torch.__version__,'transformers':transformers.__version__}
    fingerprint=hashlib.sha256(json.dumps(fingerprint_data,sort_keys=True).encode()).hexdigest()
    cache=args.output/'gallery_embeddings.npz';cache_meta=args.output/'gallery_embeddings.meta.json'
    def encode_images(paths):
        images=[]
        for p in paths:
            with Image.open(p) as im:images.append(im.convert('RGB'))
        pixels=processor(images=images,return_tensors='pt')['pixel_values'].to(args.device,dtype=dtype)
        return vision(pixel_values=pixels).image_embeds
    encode_start=time.monotonic();cache_reused=False
    with torch.inference_mode():
        # With the ordinary dollar-token embedding injected, pseudo-token
        # encoding must reduce numerically to the native CLIP forward pass.
        test_caption=f'a photo of $ that {queries[0]["instruction"]}'
        test_tokens=tokenizer(test_caption,return_tensors='pt',padding='max_length',max_length=77,truncation=True)['input_ids'].to(args.device)
        if int((test_tokens==259).sum())!=1:raise ValueError('Self-check needs one dollar marker')
        dollar_embedding=text.text_model.embeddings.token_embedding(torch.tensor([259],device=args.device))
        native_text=text(input_ids=test_tokens).text_embeds.float()
        injected_text=encode_pseudo(text,test_tokens,dollar_embedding).float()
        compatibility_cosine=float(F.cosine_similarity(native_text,injected_text,dim=-1)[0])
        compatibility_max_abs=float((native_text-injected_text).abs().max())
        compatibility_validation={
            'test':'Inject ordinary dollar-token embedding; compare with native CLIP text forward without attention_mask',
            'query_id':queries[0]['query_id'],'cosine_similarity':compatibility_cosine,
            'max_absolute_difference':compatibility_max_abs,'minimum_cosine':.99999,
            'passed':compatibility_cosine>.99999,
        }
        if not compatibility_validation['passed']:
            raise ValueError(f'Pseudo-token/native-CLIP numerical self-check failed: {compatibility_validation}')
        print('Pseudo-token compatibility self-check '+json.dumps(compatibility_validation),flush=True)
        if cache.is_file() and cache_meta.is_file() and json.loads(cache_meta.read_text()).get('fingerprint')==fingerprint:
            saved=np.load(cache,allow_pickle=False)
            if saved['signatures'].tolist()!=names:raise ValueError('Cached gallery signature alignment mismatch')
            gallery_features=torch.from_numpy(saved['embeddings']).to(args.device)
            cache_reused=True
        else:
            batches=[]
            for i in range(0,len(gallery),args.batch_size):
                raw=encode_images([x['image_path'] for x in gallery[i:i+args.batch_size]])
                batches.append(F.normalize(raw.float(),dim=-1).cpu())
                if i==0 or (i//args.batch_size)%10==0:print(f'Gallery encoded {min(i+args.batch_size,len(gallery))}/{len(gallery)}',flush=True)
            gallery_features=torch.cat(batches,dim=0).to(args.device)
            np.savez(cache,signatures=np.array(names),embeddings=gallery_features.cpu().numpy())
            dump(cache_meta,{'fingerprint':fingerprint,'n_images':len(names),'dimension':int(gallery_features.shape[1]),'sources':SOURCES})
        if not torch.isfinite(gallery_features).all():raise ValueError('Nonfinite gallery embeddings')
        gallery_norms=gallery_features.norm(dim=-1)
        if not torch.allclose(gallery_norms,torch.ones_like(gallery_norms),atol=1e-4):raise ValueError('Gallery vectors are not normalized')
        gallery_seconds=time.monotonic()-encode_start
        query_start=time.monotonic();pseudo={};reference_paths={}
        for q in queries:
            sig=q['reference_signature']
            if sig in pseudo:continue
            p=resolve_image(q.get('reference_image_path',path_by_sig.get(sig,'')))
            reference_paths[sig]=str(p)
            # Phi must see raw projected visual embeddings, not normalized vectors.
            pseudo[sig]=phi(encode_images([p]))
        results={};records=[];query_features=[];truncated=[]
        for q in queries:
            caption=f'a photo of $ that {q["instruction"]}'
            untruncated=tokenizer(caption,return_tensors='pt',truncation=False)['input_ids']
            tokens=tokenizer(caption,return_tensors='pt',padding='max_length',max_length=77,truncation=True)['input_ids'].to(args.device)
            if int((tokens==259).sum())!=1:raise ValueError(f'Expected exactly one pseudo-token marker for {q["query_id"]}')
            if untruncated.shape[1]>77:truncated.append(q['query_id'])
            vector=F.normalize(encode_pseudo(text,tokens,pseudo[q['reference_signature']]).float(),dim=-1)
            if not torch.isfinite(vector).all():raise ValueError('Nonfinite composed query embedding')
            scores=(vector@gallery_features.T)[0].cpu().numpy()
            # Sort ties by gallery signature, independent of annotation labels.
            order=np.lexsort((np.array(names),-scores))
            order=[int(i) for i in order if names[i]!=q['reference_signature']][:args.top_k]
            candidates=[names[i] for i in order]
            if len(candidates)!=args.top_k or len(set(candidates))!=args.top_k:raise ValueError('Invalid retrieved shortlist')
            results[q['query_id']]={'retrieved_items':candidates,'cosine_scores':[float(scores[i]) for i in order]}
            record={
                'query_id':q['query_id'],'intent_id':q['intent_id'],
                'reference_group':q.get('component_id',q.get('reference_group',q['reference_signature'])),
                'reference_signature':q['reference_signature'],'instruction':q['instruction'],
                'reference_image':reference_paths[q['reference_signature']],
                'reference_image_path':reference_paths[q['reference_signature']],
                'candidate_ids':candidates,'candidate_images':{x:path_by_sig[x] for x in candidates},
                'positives':sorted((set(q['positive_candidates'])&gallery_set)-{q['reference_signature']}),
                'negatives':sorted(set(q['negative_candidates'])&gallery_set),
                'retrieval_scores':[float(scores[i]) for i in order],
                'restricted_gallery':True,'gallery_size':len(names),
                'query_template':caption,'split':'development',
            }
            if set(record['positives'])&set(record['negatives']):raise ValueError('Conflicting effective gallery labels')
            if 'rewrites' in q:record['rewrites']=q['rewrites']
            records.append(record);query_features.append(vector.cpu().numpy()[0])
        if args.device.startswith('cuda'):torch.cuda.synchronize(args.device)
        query_seconds=time.monotonic()-query_start
    dump(args.output/'retrieval.json',results)
    (args.output/'retrieval_manifest.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records))
    np.savez(args.output/'query_embeddings.npz',query_ids=np.array(query_ids),embeddings=np.stack(query_features))
    metadata={
        'experiment':'restricted-gallery frozen LinCIR ViT-L development pilot',
        'full_gallery_benchmark':False,'n_gallery_images':len(names),'n_queries':len(queries),
        'n_intents':len(groups),'top_k':args.top_k,'references_excluded_from_shortlists':True,
        'sources':SOURCES,'official_repo_commit':repo_commit,'compatibility_adaptations':compatibility,
        'compatibility_validation':compatibility_validation,
        'model_paths':{'clip':str(args.clip_path),'phi':str(args.phi_path),'tokenizer':str(args.tokenizer_path)},
        'input_hashes':{'queries':sha256(args.queries),'gallery_manifest':sha256(args.gallery),'phi':sha256(args.phi_path),
                        'clip_weights':sha256(args.clip_path/'model.safetensors'),
                        'official_models_source':sha256(args.lincir_repo/'models.py'),
                        'official_injection_source':sha256(args.lincir_repo/'encode_with_pseudo_tokens.py')},
        'gallery_cache_fingerprint':fingerprint,'gallery_cache_reused':cache_reused,
        'gallery_embedding_sha256':sha256(cache),'query_embedding_sha256':sha256(args.output/'query_embeddings.npz'),
        'query_template':'a photo of $ that {instruction}','placeholder_token_id':259,
        'tokenizer_special_placeholder_id':49408,'phi_input_normalized':False,
        'final_embeddings_normalized':True,'truncated_query_ids':truncated,
        'excluded_gallery_decode_failures':decoded_failures,'missing_gallery_positives':missing_positives,
        'device':args.device,'dtype':args.dtype,'python':platform.python_version(),
        'torch':torch.__version__,'transformers':transformers.__version__,'seed':0,'tf32':False,
        'timings_seconds':{'model_load':model_load_seconds,'gallery_encoding_or_load':gallery_seconds,'queries_and_retrieval':query_seconds,'total':time.monotonic()-start},
        'gpu_name':torch.cuda.get_device_name(args.device) if args.device.startswith('cuda') else None,
        'peak_vram_bytes':torch.cuda.max_memory_allocated(args.device) if args.device.startswith('cuda') else None,
        'limitations':['Small development-only panel; no held-out evaluation.',
                       'Label-informed restricted gallery construction is a pipeline diagnostic, not an unbiased benchmark.',
                       'Results are not comparable with full-gallery published PinPoint scores.'],
    }
    dump(args.output/'retrieval_run.json',metadata)
    print(json.dumps({'status':'complete','queries':len(queries),'intents':len(groups),'gallery':len(names),'timings_seconds':metadata['timings_seconds']},indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queries',type=Path,default=ROOT/'results/model_pilot/queries.jsonl')
    p.add_argument('--gallery',type=Path,default=ROOT/'results/model_pilot/gallery_manifest.jsonl')
    p.add_argument('--output',type=Path,default=ROOT/'results/model_pilot/lincir')
    p.add_argument('--lincir-repo',type=Path,default=ROOT/'external/lincir')
    p.add_argument('--clip-path',type=Path,default=SCRATCH_MODELS/'lincir_clip')
    p.add_argument('--phi-path',type=Path,default=SCRATCH_MODELS/'lincir_phi/lincir_large.pt')
    p.add_argument('--tokenizer-path',type=Path,default=SCRATCH_MODELS/'lincir_tokenizer/tokenizer_2')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--dtype',choices=['float32','float16','bfloat16'],default='float16')
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--top-k',type=int,default=20)
    p.add_argument('--allow-incomplete-families',action='store_true')
    p.add_argument('--allow-missing-gallery-positives',action='store_true')
    args=p.parse_args()
    if args.batch_size<1 or args.top_k<1:raise ValueError('Positive batch size and top-k required')
    run(args)

if __name__=='__main__':main()
