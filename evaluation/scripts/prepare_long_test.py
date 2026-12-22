"""Extend the frozen SHERLOCK test set with disjoint composite passages."""
import json, random, hashlib, string, re
from pathlib import Path
from prepare_test_dataset import rows, fingerprint
ABC=string.ascii_uppercase

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    root=Path.cwd(); data=root/'pilot/data'; out=root/'evaluation/data'
    audit=json.loads((out/'dataset_audit.json').read_text(encoding='utf-8'))
    source=data/'train_remaining.jsonl'; original=out/'unused_test.jsonl'
    dest=out/'combined_test.jsonl'; manifest=out/'long_test_audit.json'
    if dest.exists() or manifest.exists(): raise SystemExit('Output exists; refusing overwrite.')
    if digest(source)!=audit['source_sha256']: raise SystemExit('Source fingerprint mismatch.')
    log_max=max(r['step'] for r in rows(root/'full-continuation/training.jsonl'))
    if log_max>audit['last_logged_step']: raise SystemExit('Training advanced; re-audit before testing.')
    old=list(rows(original)); reserved={r['source_index'] for r in old}
    if len(old)!=2000 or reserved!=set(audit['reserved_zero_based_indices']): raise SystemExit('Original test mismatch.')
    order=list(range(audit['total_rows'])); random.Random(audit['shuffle_seed']).shuffle(order)
    exposed=set(order[:audit['excluded_rows']]); del order
    blocked={fingerprint(r['target']) for r in old}
    for name in ('train','train_additional_90k','validation','test'):
        for r in rows(data/(name+'.jsonl')): blocked.add(fingerprint(r['target']))
    for i,r in enumerate(rows(source)):
        if i in exposed: blocked.add(fingerprint(r['target']))
    rng=random.Random(20261223); pool=[]; seen=set()
    for i,r in enumerate(rows(source)):
        if i in exposed or i in reserved: continue
        t=r['target'].strip().upper(); h=fingerprint(t)
        if h in blocked or h in seen or not 30<=len(t)<=450 or not re.search('[A-Z]',t): continue
        seen.add(h); pool.append((i,t))
    rng.shuffle(pool); print('Eligible component rows:',len(pool),flush=True)
    # Isogram keywords matching the existing encryption tool, not arbitrary permutations.
    keys=['PRISON','CUSTOMIZE','BUTLER','SHERLOCK','BLACKOUT','NIGHTFALL','JUPITER','PHOENIX','DYNAMIC','QUICK','WIZARD','VORTEX','FALCON','MATRIX','JUNGLE','KINGDOM','HUNTER','FROST','GALAXY','CIPHER']
    keys=[k for k in keys if len(set(k))==len(k)]
    generated=[]; used=[]; pos=0
    for low,high,count in [(501,1000,200),(1001,2000,200),(2001,5000,200),(5001,10000,100)]:
        for _ in range(count):
            goal=rng.randint(low,high); parts=[]; ids=[]; length=0
            while length<goal:
                if pos>=len(pool): raise SystemExit('Insufficient component rows.')
                i,t=pool[pos]; pos+=1
                if t[-1] not in '.!?': t+='.'
                extra=len(t)+(1 if parts else 0)
                if length+extra>high:
                    if length>=low: break
                    continue
                parts.append(t); ids.append(i); length+=extra
            text=' '.join(parts)
            if not low<=len(text)<=high: raise RuntimeError('Length invariant failed')
            key=rng.choice(keys); alphabet=key+''.join(c for c in ABC if c not in key)
            generated.append(dict(source_index=-(len(generated)+1),source_indices=ids,input=text.translate(str.maketrans(ABC,alphabet)),target=text,keyword=key,cipher_alphabet=alphabet,category='composite'))
            used.extend(ids)
    assert len(used)==len(set(used)) and not set(used)&reserved
    with dest.open('x',encoding='utf-8') as f:
        for r in old+generated: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    report=dict(original_rows=len(old),composite_rows=len(generated),total_rows=len(old)+len(generated),component_rows=len(used),reserved_component_indices=used,seed=20261223,source_sha256=digest(source),original_sha256=digest(original),combined_sha256=digest(dest),keyword_pool=keys,limitations='Synthetic composite passages; exact normalized plaintext exclusion only. Reserve all component rows and plaintext duplicates from future training.')
    manifest.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='reserved_component_indices'},indent=2)); print('Saved:',dest)
if __name__=='__main__': main()
