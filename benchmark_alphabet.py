"""Evaluate frozen portal alphabet completion; run from SHERLOCK root."""
import ast, hashlib, itertools, json, os, string, time
from pathlib import Path
from collections import Counter
from rapidfuzz.distance import Levenshtein
from sherlock_linguistic import decode
from replay_sherlock_v5 import metrics
ABC=string.ascii_uppercase
root=Path.cwd(); results=root/'evaluation/results'
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    rows=[json.loads(l) for l in p.read_text(encoding='utf8').splitlines() if l.strip()]
    d={r['source_index']:r for r in rows}
    if len(d)!=len(rows): raise ValueError('Duplicate sample IDs')
    return d
paths=[root/'evaluation/data/final_test.jsonl',results/'final-neural.jsonl',results/'final-v6.jsonl',root/'sherlock_portal_cloud.py']
if digest(paths[0])!='f45788a7675813cf25f0f7821f79ec12e77eee867abc774625cd1df925294b97': raise ValueError('Dataset mismatch')
dataset,neural,v6=map(read,paths[:3])
assert len(dataset)==2700 and dataset.keys()==neural.keys()==v6.keys()
portal=ast.parse(paths[3].read_text(encoding='utf-8-sig'))
nodes=[n for n in portal.body if (isinstance(n,ast.FunctionDef) and n.name=='finish_alphabet') or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PANGRAM_PROBES' for t in n.targets))]
assert len(nodes)==2
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(paths[3]),'exec'),globals())
adapter=root/'backups/checkpoint-41250/best'
for name,h in {'adapter_config.json':'e66e17e825b70557531bcad83cf2a00d24fd1a97186e5953fe83b7c07828a37d','adapter_model.safetensors':'089c9a43642f9025dbbf60700ca24f36cb6d216fc89a40cc83c9a5990e3c4285'}.items():
    assert digest(adapter/name)==h, 'Adapter mismatch'
model=None
def predict(text):
    global model,tok,torch
    if model is None:
        os.environ.setdefault('HF_HOME',str(root/'cache/huggingface')); os.environ.setdefault('HF_HUB_OFFLINE','1')
        import torch
        from transformers import AutoModelForSeq2SeqLM,ByT5Tokenizer
        from peft import PeftModel
        base=str(root/'pilot/base') if (root/'pilot/base/pytorch_model.bin').exists() else 'google/byt5-small'
        model=PeftModel.from_pretrained(AutoModelForSeq2SeqLM.from_pretrained(base,revision='68377bdc18a2ffec8a0533fef03b1c513a4dd49d',use_kernels=False),str(adapter)).to(device='cuda',dtype=torch.float32).eval(); tok=ByT5Tokenizer()
    with torch.inference_mode():
        inputs=tok(text,return_tensors='pt').to('cuda')
        return tok.decode(model.generate(**inputs,max_new_tokens=max(192,inputs['input_ids'].shape[-1]+24))[0],skip_special_tokens=True)
def truth(r):
    p,c=r['target'].upper(),r['input'].upper()
    if len(p)!=len(c): raise ValueError('Unaligned truth')
    m={}
    for a,b in zip(p,c):
        if a in ABC:
            if b not in ABC or (a in m and m[a]!=b): raise ValueError('Invalid substitution')
            m[a]=b
        elif a!=b: raise ValueError('Nonletter mismatch')
    if len(set(m.values()))!=len(m): raise ValueError('Nonbijective truth')
    if 'cipher_alphabet' in r:
        full=dict(zip(ABC,r['cipher_alphabet'])); assert len(full)==26 and set(full.values())==set(ABC) and all(full[k]==v for k,v in m.items()); return full
    if len(m)==25: m[next(iter(set(ABC)-m.keys()))]=next(iter(set(ABC)-set(m.values())))
    return m
def score(m,t):
    return dict(assigned=sum(m[k] in ABC for k in ABC),known=len(t),correct=sum(m[k]==v for k,v in t.items()),wrong=sum(m[k] in ABC and m[k]!=v for k,v in t.items()),full_key_correct=(all(m[k]==v for k,v in t.items()) if len(t)==26 else None))
out=results/'final-alphabet.jsonl'; summary=results/'final-alphabet.summary.json'; manifest=results/'final-alphabet.manifest.json'
meta={str(p.relative_to(root)):digest(p) for p in paths}; meta['script']=digest(Path(__file__)); meta['device']='cuda-fp32'; meta['adapter']={p.name:digest(p) for p in adapter.glob('adapter*')}
if manifest.exists(): assert json.loads(manifest.read_text())==meta,'Manifest mismatch'
else:
    assert not out.exists(); manifest.write_text(json.dumps(meta,indent=2))
# Validate all ground truth before inference.
truths={i:truth(r) for i,r in dataset.items()}
for i,r in dataset.items():
    assert neural[i]['ciphertext']==r['input'] and neural[i]['reference']==r['target']
    assert decode(r['input'],v6[i]['mapping'])==v6[i]['optimized'] and metrics(r['target'],v6[i]['optimized'])==v6[i]['metrics']
if out.exists():
    data=out.read_bytes(); lines=data.splitlines(keepends=True)
    if lines and not lines[-1].endswith(b'\n'): out.write_bytes(b''.join(lines[:-1]))
    done=read(out)
else: done={}
assert done.keys()<=dataset.keys()
start=time.perf_counter()
with out.open('a',encoding='utf8') as f:
    for i,r in dataset.items():
        if i in done: continue
        m=v6[i]['mapping']; t=truths[i]; missing=sum(m[k]=='?' for k in ABC)
        final,notes=finish_alphabet(m,predict)
        added={k:final[k] for k in notes}
        row=dict(source_index=i,missing_before=missing,method=('elimination' if missing==1 else 'pangram' if missing==2 else 'none'),before=score(m,t),after=score(final,t),added=added,added_correct=sum(t.get(k)==v for k,v in added.items()),added_wrong=sum(k in t and t[k]!=v for k,v in added.items()),added_unverifiable=sum(k not in t for k in added),mapping=final,metrics=metrics(r['target'],decode(r['input'],final)))
        f.write(json.dumps(row)+'\n'); f.flush(); os.fsync(f.fileno()); done[i]=row
        if len(done)%100==0: print(f'{len(done)}/2700',flush=True)
def aggregate(rows):
    n=len(rows); result={'samples':n}
    for stage in ('before','after'):
        s=[r[stage] for r in rows]; full=[x for x in s if x['full_key_correct'] is not None]; known=sum(x['known'] for x in s)
        result[stage]=dict(completeness=sum(x['assigned'] for x in s)/(26*n) if n else None,known_mapping_accuracy=sum(x['correct'] for x in s)/known if known else None,known_wrong=sum(x['wrong'] for x in s),full_key_eligible=len(full),full_key_correct=sum(x['full_key_correct'] for x in full),full_key_recovery=sum(x['full_key_correct'] for x in full)/len(full) if full else None)
    result.update(completed_samples=sum(bool(r['added']) for r in rows),added_correct=sum(r['added_correct'] for r in rows),added_wrong=sum(r['added_wrong'] for r in rows),added_unverifiable=sum(r['added_unverifiable'] for r in rows))
    return result
rows=list(done.values()); report={'overall':aggregate(rows),'elimination':aggregate([r for r in rows if r['method']=='elimination']),'pangram':aggregate([r for r in rows if r['method']=='pangram']),'plaintext_after':{'macro_letter':sum(r['metrics']['letter_accuracy'] for r in rows)/len(rows),'micro_letter':1-sum(r['metrics']['letter_errors'] for r in rows)/sum(r['metrics']['reference_letters'] for r in rows),'word':sum(r['metrics']['word_accuracy'] for r in rows)/len(rows),'exact':sum(r['metrics']['exact'] for r in rows)/len(rows)},'session_seconds':time.perf_counter()-start,'note':'Synthetic probes are not independent key evidence; unknown ground truth is not counted as correct. GPU FP32 rather than cloud CPU.'}
summary.write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
