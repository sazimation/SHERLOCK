"""Frozen SHERLOCK V4 evaluation; run from project root."""
import argparse, ast, hashlib, json, os, time, string, re
from pathlib import Path
from collections import Counter, defaultdict
from rapidfuzz.distance import Levenshtein

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--limit',type=int,default=0); p.add_argument('--device',default='cuda'); p.add_argument('--name',default='checkpoint-41250'); a=p.parse_args()
    root=Path.cwd(); os.environ.setdefault('HF_HOME',str(root/'cache/huggingface')); os.environ.setdefault('HF_HUB_OFFLINE','1')
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, ByT5Tokenizer
    portal=root/'sherlock_portal_v4.py'; dataset=root/'evaluation/data/combined_test.jsonl'; adapter=root/'backups/checkpoint-41250/best'
    # Load exact pure functions from V4 without executing Streamlit UI.
    names={'split_passage','infer_mapping','unique_mapping','statistical_output'}
    tree=ast.parse(portal.read_text(encoding='utf-8-sig')); nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes}!=names: raise SystemExit('Unexpected portal functions')
    env=dict(ABC=string.ascii_uppercase,re=re,Counter=Counter,Levenshtein=Levenshtein)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(portal),'exec'),env)
    split,vote,assign,reconstruct=[env[n] for n in ('split_passage','infer_mapping','unique_mapping','statistical_output')]
    rows=[json.loads(l) for l in dataset.read_text(encoding='utf-8').splitlines() if l.strip()]; rows=([rows[i] for i in sorted(set([0,1,2,3,4,5,6,7,8,9,2000,2001,2200,2201,2400,2401,2600,2601,2698,2699]))] if a.limit==20 and len(rows)==2700 else rows[:a.limit]) if a.limit else rows
    out=root/'evaluation/results'; out.mkdir(parents=True,exist_ok=True); path=out/(a.name+'.jsonl'); summary=out/(a.name+'_summary.json'); manifest=out/(a.name+'_manifest.json')
    meta=dict(dataset=digest(dataset),portal=digest(portal),adapter={f.name:digest(f) for f in sorted(adapter.glob('adapter*'))},count=len(rows),device=a.device,torch=torch.__version__,chunk_size=150,min_tokens=192)
    if manifest.exists():
        if json.loads(manifest.read_text())!=meta: raise SystemExit('Manifest mismatch; use a new --name')
    else:
        if path.exists(): raise SystemExit('Missing manifest for existing results')
        manifest.write_text(json.dumps(meta,indent=2))
    done={r['source_index']:r for r in (json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip())} if path.exists() else {}
    if a.device=='cuda' and not torch.cuda.is_available(): raise SystemExit('CUDA unavailable')
    local=root/'pilot/base'; base=str(local) if (local/'pytorch_model.bin').exists() else 'google/byt5-small'
    model=PeftModel.from_pretrained(AutoModelForSeq2SeqLM.from_pretrained(base,revision='68377bdc18a2ffec8a0533fef03b1c513a4dd49d',use_kernels=False),str(adapter)).to(a.device).eval(); tok=ByT5Tokenizer()
    def metrics(ref,pred):
        # Retain unknown symbols as errors in letter scoring; ignore formatting only.
        letters=lambda s: re.sub('[^A-Z?]','',s.upper())
        x,y=letters(ref),letters(pred); wx,wy=ref.upper().split(),pred.upper().split()
        return dict(letter_accuracy=max(0,1-Levenshtein.distance(x,y)/max(1,len(x))),word_accuracy=max(0,1-Levenshtein.distance(wx,wy)/max(1,len(wx))),exact=ref==pred,letter_errors=Levenshtein.distance(x,y),reference_letters=len(x))
    start=time.perf_counter(); initial=len(done)
    with path.open('a',encoding='utf-8') as f, torch.inference_mode():
        for row in rows:
            idx=row['source_index']
            if idx in done: continue
            c=row['input']; t=row['target']; records=[]; parts=[]; prev=0; capped=0; tick=time.perf_counter()
            for lo,hi,chunk in split(c,150):
                inputs=tok(chunk,return_tensors='pt').to(a.device); cap=max(192,inputs['input_ids'].shape[-1]+24)
                output=model.generate(**inputs,max_new_tokens=cap); pred=tok.decode(output[0],skip_special_tokens=True); capped+=int(len(output[0])-1>=cap)
                records.append((lo,hi,pred)); parts.extend([c[prev:lo],pred]); prev=hi
            raw=''.join(parts+[c[prev:]]); votes=vote(c,records); abc=string.ascii_uppercase; forward={p:Counter({k:votes[k][p] for k in abc if votes[k][p]}) for p in abc}; mapping=assign(forward); stat=reconstruct(c,mapping)
            total=sum(sum(v.values()) for v in votes.values()); support=sum(forward[p][k] for p,k in mapping.items() if k in abc)
            r=dict(source_index=idx,length=len(t),ciphertext=c,reference=t,raw=raw,statistical=stat,mapping=mapping,agreement=support/total if total else None,raw_metrics=metrics(t,raw),statistical_metrics=metrics(t,stat),seconds=time.perf_counter()-tick,capped_chunks=capped)
            f.write(json.dumps(r,ensure_ascii=False)+'\n'); f.flush(); done[idx]=r
            if len(done)%10==0 or len(done)==len(rows): print(f'{len(done)}/{len(rows)} | ETA {(time.perf_counter()-start)/max(1,len(done)-initial)*(len(rows)-len(done))/60:.1f} min',flush=True)
    def aggregate(rs):
        result={'samples':len(rs),'mean_seconds':sum(r['seconds'] for r in rs)/len(rs),'capped_chunks':sum(r['capped_chunks'] for r in rs)}
        for k in ('raw','statistical'):
            ms=[r[k+'_metrics'] for r in rs]; result[k]={m:sum(x[m] for x in ms)/len(ms) for m in ('letter_accuracy','word_accuracy','exact')}; result[k]['micro_letter_accuracy']=max(0,1-sum(x['letter_errors'] for x in ms)/max(1,sum(x['reference_letters'] for x in ms)))
        return result
    groups=defaultdict(list)
    for r in done.values(): groups[next((str(b) for b in (25,50,100,250,500,1000,2000,5000,10000) if r['length']<=b),'10000+')].append(r)
    report={'overall':aggregate(list(done.values())),'by_length':{k:aggregate(v) for k,v in groups.items()}}; summary.write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); print('Saved:',summary)
if __name__=='__main__': main()
