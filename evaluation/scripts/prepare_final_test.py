"""Create a disjoint, length-matched held-out SHERLOCK dataset. Run from repository root."""
import hashlib, json, random, string, re
from pathlib import Path
from collections import Counter, defaultdict
from prepare_test_dataset import rows, fingerprint

SEED=20261224
ABC=string.ascii_uppercase
SHORT={25:93,50:159,100:764,250:915,500:69}
LONG={1000:200,2000:200,5000:200,10000:100}
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def require(ok,msg):
    if not ok: raise SystemExit(msg)
def main():
    root=Path.cwd(); data=root/'pilot/data'; out=root/'evaluation/data'; run=root/'full-continuation'
    dest=out/'final_test.jsonl'; manifest=out/'final_test_audit.json'
    require(not dest.exists() and not manifest.exists(),'Final output already exists; refusing overwrite.')
    a=json.loads((out/'dataset_audit.json').read_text()); b=json.loads((out/'long_test_audit.json').read_text())
    source=data/'train_remaining.jsonl'; old=out/'unused_test.jsonl'; combined=out/'combined_test.jsonl'
    require(digest(source)==a['source_sha256']==b['source_sha256'],'Source hash mismatch')
    require(digest(old)==b['original_sha256'] and digest(combined)==b['combined_sha256'],'Development hash mismatch')
    cfg=json.loads((run/'config.json').read_text()); require((cfg['batch'],cfg['shuffle_seed'],cfg['train_split'],cfg['steps'])==(4,299,'train_remaining',149365),'Training configuration mismatch')
    log=max(r['step'] for r in rows(run/'training.jsonl')); require(log==a['last_logged_step'],'Training log changed; re-audit')
    n=a['total_rows']; order=list(range(n)); random.Random(a['shuffle_seed']).shuffle(order); exposed=set(order[:a['excluded_rows']]); del order
    short_ids=set(a['reserved_zero_based_indices']); long_ids=set(b['reserved_component_indices']); dev=short_ids|long_ids
    require(len(short_ids)==2000 and len(long_ids)==16757 and not short_ids&long_ids and not dev&exposed,'Development index mismatch')
    records=list(rows(combined)); require(len(records)==2700,'Development count mismatch')
    require({r['source_index'] for r in records if r['source_index']>=0}==short_ids and {i for r in records for i in r.get('source_indices',[])}==long_ids,'Development component mismatch')
    blocked={fingerprint(r['target']) for r in records}
    prior=[data/(x+'.jsonl') for x in ('train','train_additional_90k','validation','test')]
    for p in prior:
        for r in rows(p): blocked.add(fingerprint(r['target']))
    count=0
    for i,r in enumerate(rows(source)):
        count+=1
        if i in exposed or i in dev: blocked.add(fingerprint(r['target']))
    require(count==n,'Source count mismatch')
    rng=random.Random(SEED); buckets=defaultdict(list); seen=set(); pool=[]
    for i,r in enumerate(rows(source)):
        t=r['target']; h=fingerprint(t)
        if i in exposed or i in dev or h in blocked or h in seen or not re.search('[A-Za-z]',t): continue
        seen.add(h)
        k=next((k for k in SHORT if len(t)<=k),None)
        if k: buckets[k].append((i,r))
    selected=[]; used=set()
    for k,num in SHORT.items():
        require(len(buckets[k])>=num,f'Insufficient short bucket {k}')
        for i,r in rng.sample(buckets[k],num):
            selected.append(dict(source_index=i,input=r['input'],target=r['target'])); used.add(i)
    for group in buckets.values():
        for i,r in group:
            t=r['target'].strip().upper()
            if i not in used and 30<=len(t)<=450: pool.append((i,t))
    rng.shuffle(pool); pos=0; components=[]; keys=b['keyword_pool']; low=501
    for high,num in LONG.items():
        for _ in range(num):
            goal=rng.randint(low,high); parts=[]; ids=[]; length=0
            while length<goal:
                require(pos<len(pool),'Insufficient composite pool')
                i,t=pool[pos]; pos+=1
                if t[-1] not in '.!?': t+='.'
                extra=len(t)+bool(parts)
                if length+extra>high:
                    if length>=low: break
                    continue
                parts.append(t); ids.append(i); length+=extra
            text=' '.join(parts); require(low<=len(text)<=high,'Composite length mismatch')
            key=rng.choice(keys); alphabet=key+''.join(c for c in ABC if c not in key)
            selected.append(dict(source_index=-(len(selected)-1999),source_indices=ids,input=text.translate(str.maketrans(ABC,alphabet)),target=text,keyword=key,cipher_alphabet=alphabet,category='composite')); components.extend(ids)
        low=high+1
    require(len(components)==len(set(components)) and not set(components)&(used|dev|exposed),'Component overlap')
    bounds=list(SHORT)+list(LONG); counts=Counter(next(k for k in bounds if len(r['target'])<=k) for r in selected)
    require(counts==Counter(SHORT|LONG),'Length distribution mismatch')
    hashes=[fingerprint(r['target']) for r in selected]; require(len(set(hashes))==2700 and not set(hashes)&blocked,'Plaintext overlap')
    with dest.open('x',encoding='utf-8',newline='\n') as f:
        for r in selected: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    report=dict(seed=SEED,total_rows=2700,length_upper_bound_counts=dict(counts),source_sha256=digest(source),development_sha256=digest(combined),final_sha256=digest(dest),prior_sha256={p.name:digest(p) for p in prior},training_log_sha256=digest(run/'training.jsonl'),excluded_training_rows=len(exposed),excluded_development_rows=len(dev),reserved_zero_based_indices=sorted(used),reserved_component_indices=components,keyword_pool=keys,limitations='Exact normalized plaintext exclusion; historical exposure and pretraining contamination cannot be ruled out. Composite passages synthetic; same keyword pool as development, not a novel-key test.')
    with manifest.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ('reserved_zero_based_indices','reserved_component_indices')},indent=2))
if __name__=='__main__': main()
