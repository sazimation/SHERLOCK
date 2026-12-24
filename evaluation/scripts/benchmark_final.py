"""Batched SHERLOCK V4 evaluation (V4); run from project root."""
import argparse, ast, hashlib, json, os, time, string, re
from pathlib import Path
from collections import Counter, defaultdict
from rapidfuzz.distance import Levenshtein

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--limit',type=int,default=0); p.add_argument('--device',default='cuda'); p.add_argument('--name',default='final-neural'); p.add_argument('--batch-size',type=int,default=128); p.add_argument('--window',type=int,default=128); p.add_argument('--precision',choices=['fp32','bf16'],default='fp32'); p.add_argument('--merge',action='store_true'); p.add_argument('--compare',default=None); a=p.parse_args(); assert a.batch_size>0 and a.window>0
    root=Path.cwd(); os.environ.setdefault('HF_HOME',str(root/'cache/huggingface')); os.environ.setdefault('HF_HUB_OFFLINE','1')
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, ByT5Tokenizer, StoppingCriteria, StoppingCriteriaList
    portal=root/'sherlock_portal_v4.py'; dataset=root/'evaluation/data/final_test.jsonl'; adapter=root/'backups/checkpoint-41250/best'
    if digest(dataset) != 'f45788a7675813cf25f0f7821f79ec12e77eee867abc774625cd1df925294b97': raise SystemExit('Final dataset hash mismatch')
    expected={'adapter_config.json':'e66e17e825b70557531bcad83cf2a00d24fd1a97186e5953fe83b7c07828a37d','adapter_model.safetensors':'089c9a43642f9025dbbf60700ca24f36cb6d216fc89a40cc83c9a5990e3c4285'}
    if any(digest(adapter/k)!=v for k,v in expected.items()): raise SystemExit('Frozen adapter mismatch')
    if a.limit or a.merge or a.precision!='fp32' or a.device!='cuda' or a.batch_size!=128 or a.window!=128 or a.compare or a.name!='final-neural': raise SystemExit('Use frozen final configuration')
    # Load exact pure functions from V4 without executing Streamlit UI.
    names={'split_passage','infer_mapping','unique_mapping','statistical_output'}
    tree=ast.parse(portal.read_text(encoding='utf-8-sig')); nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes}!=names: raise SystemExit('Unexpected portal functions')
    env=dict(ABC=string.ascii_uppercase,re=re,Counter=Counter,Levenshtein=Levenshtein)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(portal),'exec'),env)
    split,vote,assign,reconstruct=[env[n] for n in ('split_passage','infer_mapping','unique_mapping','statistical_output')]
    rows=[json.loads(l) for l in dataset.read_text(encoding='utf-8').splitlines() if l.strip()]; rows=([rows[i] for i in sorted(set([0,1,2,3,4,5,6,7,8,9,2000,2001,2200,2201,2400,2401,2600,2601,2698,2699]))] if a.limit==20 and len(rows)==2700 else rows[:a.limit]) if a.limit else rows
    out=root/'evaluation/results'; out.mkdir(parents=True,exist_ok=True); path=out/(a.name+'.jsonl'); summary=out/(a.name+'_summary.json'); manifest=out/(a.name+'_manifest.json')
    meta=dict(script=digest(Path(__file__)),dataset=digest(dataset),portal=digest(portal),adapter={f.name:digest(f) for f in sorted(adapter.glob('adapter*'))},count=len(rows),device=a.device,torch=torch.__version__,chunk_size=150,min_tokens=192,version=4,precision=a.precision,merge=a.merge,batch_size=a.batch_size,window=a.window)
    if manifest.exists():
        if json.loads(manifest.read_text())!=meta: raise SystemExit('Manifest mismatch; use a new --name')
    else:
        if path.exists(): raise SystemExit('Missing manifest for existing results')
        manifest.write_text(json.dumps(meta,indent=2))
    if path.exists():
        with path.open('r+b') as f:
            while True:
                offset=f.tell(); line=f.readline()
                if not line: break
                if not line.endswith(b'\n'):
                    f.seek(offset); f.truncate(); break
                json.loads(line)
    done={r['source_index']:r for r in (json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip())} if path.exists() else {}
    expected_rows={r['source_index']:r for r in rows}
    if any(i not in expected_rows or r['ciphertext']!=expected_rows[i]['input'] or r['reference']!=expected_rows[i]['target'] for i,r in done.items()): raise SystemExit('Saved row mismatch')
    if a.device=='cuda' and not torch.cuda.is_available(): raise SystemExit('CUDA unavailable')
    local=root/'pilot/base'; base=str(local) if (local/'pytorch_model.bin').exists() else 'google/byt5-small'
    model=PeftModel.from_pretrained(AutoModelForSeq2SeqLM.from_pretrained(base,revision='68377bdc18a2ffec8a0533fef03b1c513a4dd49d',use_kernels=False),str(adapter)).to(a.device).eval()
    if a.merge: model=model.merge_and_unload().eval()
    if a.precision=='bf16':
        if a.device!='cuda' or not torch.cuda.is_bf16_supported(): raise SystemExit('BF16 unavailable')
        model=model.to(torch.bfloat16)
    tok=ByT5Tokenizer()
    batch_size=a.batch_size
    class IndividualLimits(StoppingCriteria):
        def __init__(self, caps):
            self.caps = torch.tensor(caps, device=a.device)
        def __call__(self, input_ids, scores, **kwargs):
            return input_ids.shape[-1]-1 >= self.caps
    def generate_batch(items):
        nonlocal batch_size
        try:
            inputs=tok([x[3] for x in items],padding=True,return_tensors='pt').to(a.device)
            caps=[x[4] for x in items]
            outputs=model.generate(**inputs,max_new_tokens=max(caps),use_cache=True,
                stopping_criteria=StoppingCriteriaList([IndividualLimits(caps)])).cpu().tolist()
            eos=model.generation_config.eos_token_id
            eos=set(eos if isinstance(eos,list) else [eos])
            result=[]
            for ids,cap in zip(outputs,caps):
                ids=ids[:cap+1]
                end=next((i+1 for i,v in enumerate(ids[1:],1) if v in eos),len(ids))
                result.append((tok.decode(ids[:end],skip_special_tokens=True),int(end-1>=cap)))
            return result
        except torch.cuda.OutOfMemoryError:
            if len(items)==1: raise
        # Exception scope has ended, allowing failed allocations to be released.
        torch.cuda.empty_cache()
        batch_size=max(1,min(batch_size,len(items)//2))
        print(f'CUDA OOM: reducing batch size to {batch_size}',flush=True)
        result=[]; pos=0
        while pos<len(items):
            part=items[pos:pos+batch_size]; result.extend(generate_batch(part)); pos+=len(part)
        return result
    def metrics(ref,pred):
        # Retain unknown symbols as errors in letter scoring; ignore formatting only.
        letters=lambda s: re.sub('[^A-Z?]','',s.upper())
        x,y=letters(ref),letters(pred); wx,wy=ref.upper().split(),pred.upper().split()
        return dict(letter_accuracy=max(0,1-Levenshtein.distance(x,y)/max(1,len(x))),word_accuracy=max(0,1-Levenshtein.distance(wx,wy)/max(1,len(wx))),exact=ref==pred,letter_errors=Levenshtein.distance(x,y),reference_letters=len(x))
    start=time.perf_counter(); initial=len(done)
    with path.open('a',encoding='utf-8') as f, torch.inference_mode():
        pending=[row for row in rows if row['source_index'] not in done]
        for offset in range(0,len(pending),a.window):
            window=pending[offset:offset+a.window]; tick=time.perf_counter(); items=[]; results={}; counts={}; allocated=defaultdict(float)
            for row in window:
                idx=row['source_index']; chunks=list(split(row['input'],150)); counts[idx]=len(chunks)
                for j,(lo,hi,chunk) in enumerate(chunks):
                    n=len(tok(chunk)['input_ids']); cap=max(192,n+24)
                    items.append((idx,j,(lo,hi),chunk,cap,n))
            total_chunks=sum(counts.values()); completed=0
            items.sort(key=lambda x:x[5])
            pos=0
            while pos<len(items):
                batch=items[pos:pos+batch_size]; bt=time.perf_counter()
                predictions=generate_batch(batch); duration=time.perf_counter()-bt
                for (idx,j,(lo,hi),_,cap,n), (pred,capped) in zip(batch,predictions):
                    results[idx,j]=(lo,hi,pred,capped)
                    allocated[idx]+=duration/len(batch)
                pos+=len(batch); completed+=len(batch)
                print(f'Rows {len(done)}/{len(rows)} | window chunks {completed}/{total_chunks} | batch {len(batch)} | {len(batch)/max(duration,1e-9):.2f} chunks/s',flush=True)
            for row in window:
                rt=time.perf_counter(); idx=row['source_index']; c=row['input']; t=row['target']; records=[]; parts=[]; prev=0; capped=0
                for j in range(counts[idx]):
                    lo,hi,pred,hit=results[idx,j]; capped+=hit; records.append((lo,hi,pred)); parts.extend([c[prev:lo],pred]); prev=hi
                raw=''.join(parts+[c[prev:]]); votes=vote(c,records); abc=string.ascii_uppercase; forward={p:Counter({k:votes[k][p] for k in abc if votes[k][p]}) for p in abc}; mapping=assign(forward); stat=reconstruct(c,mapping)
                total=sum(sum(v.values()) for v in votes.values()); support=sum(forward[p][k] for p,k in mapping.items() if k in abc)
                r=dict(source_index=idx,length=len(t),ciphertext=c,reference=t,raw=raw,statistical=stat,mapping=mapping,agreement=support/total if total else None,raw_metrics=metrics(t,raw),statistical_metrics=metrics(t,stat),seconds=allocated[idx]+time.perf_counter()-rt,capped_chunks=capped,chunk_count=counts[idx])
                done[idx]=r
            elapsed=time.perf_counter()-tick
            overhead=max(0,elapsed-sum(done[x['source_index']]['seconds'] for x in window))
            for row in window:
                r=done[row['source_index']]; r['seconds']+=overhead/len(window); f.write(json.dumps(r,ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())
            print(f'{len(done)}/{len(rows)} | ETA {(time.perf_counter()-start)/max(1,len(done)-initial)*(len(rows)-len(done))/60:.1f} min (rough)',flush=True)
    def aggregate(rs):
        result={'samples':len(rs),'mean_seconds':sum(r['seconds'] for r in rs)/len(rs),'capped_chunks':sum(r['capped_chunks'] for r in rs)}
        for k in ('raw','statistical'):
            ms=[r[k+'_metrics'] for r in rs]; result[k]={m:sum(x[m] for x in ms)/len(ms) for m in ('letter_accuracy','word_accuracy','exact')}; result[k]['micro_letter_accuracy']=max(0,1-sum(x['letter_errors'] for x in ms)/max(1,sum(x['reference_letters'] for x in ms)))
        return result
    groups=defaultdict(list)
    for r in done.values(): groups[next((str(b) for b in (25,50,100,250,500,1000,2000,5000,10000) if r['length']<=b),'10000+')].append(r)
    report={'timing_note':'seconds are allocated batch processing time, not standalone passage latency','total_allocated_seconds':sum(r['seconds'] for r in done.values()),'overall':aggregate(list(done.values())),'by_length':{k:aggregate(v) for k,v in groups.items()}}; summary.write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); print('Saved:',summary)
    print(f'Current run wall seconds (excluding model loading): {time.perf_counter()-start:.2f}',flush=True)
    if a.compare:
        baseline={r['source_index']:r for r in map(json.loads, (out/(a.compare+'.jsonl')).read_text(encoding='utf-8').splitlines())}
        common=[(r,baseline[i]) for i,r in done.items() if i in baseline]
        if not common or any(r['reference']!=b['reference'] or r['ciphertext']!=b['ciphertext'] for r,b in common): raise SystemExit('Comparison dataset mismatch')
        comparison={'matched_samples':len(common),'raw_identical':sum(r['raw']==b['raw'] for r,b in common),'statistical_identical':sum(r['statistical']==b['statistical'] for r,b in common),'baseline':aggregate([b for r,b in common]),'optimized':aggregate([r for r,b in common])}
        (out/(a.name+'_comparison.json')).write_text(json.dumps(comparison,indent=2)); print(json.dumps(comparison,indent=2))
if __name__=='__main__': main()
