"""Cipher-only baselines using SHERLOCK V6's unchanged language score."""
import os, argparse, json, random, math, time, hashlib, re, string
from collections import Counter, defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from sherlock_optimizer import word_score, language_model
from sherlock_linguistic import decode
from replay_sherlock_v5 import metrics
ABC=string.ascii_uppercase
FREQ='ETAOINSHRDLCUMWFGYPBVKJXQZ'
def solve(cipher,seed,steps,restarts,method="all"):
    rng=random.Random(seed)
    tokens=Counter(re.findall('[A-Z]+',cipher.upper()))
    counts=Counter(''.join(re.findall('[A-Z]+',cipher.upper())))
    order=sorted(ABC,key=lambda c:(-counts[c],c))
    initial=dict(zip(order,FREQ))
    index={c:set(w for w in tokens if c in w) for c in ABC}
    def output(inv):return decode(cipher,{p:c for c,p in inv.items()})
    def search(anneal):
        best_score=-math.inf; best=None; evaluations=0
        for restart in range(restarts):
            m=initial.copy() if restart==0 else dict(zip(ABC,rng.sample(list(ABC),26)))
            def score(w):return tokens[w]*word_score(''.join(m[c] for c in w))
            scores={w:score(w) for w in tokens}; total=sum(scores.values())
            if total>best_score:best_score,best=total,m.copy()
            for i in range(steps):
                a,b=rng.sample(ABC,2); affected=index[a]|index[b]
                if not affected:continue
                m[a],m[b]=m[b],m[a]
                new={w:score(w) for w in sorted(affected)}; delta=sum(new[w]-scores[w] for w in new); evaluations+=1
                temp=max(.05, max(2.,math.sqrt(sum(tokens.values())))*(.05/max(2.,math.sqrt(sum(tokens.values()))))**(i/max(1,steps-1)))
                if delta>0 or (anneal and rng.random()<math.exp(min(0,delta/temp))):
                    scores.update(new);total+=delta
                    if total>best_score:best_score,best=total,m.copy()
                else:m[a],m[b]=m[b],m[a]
        return output(best),evaluations
    t=time.perf_counter(); freq=output(initial); ft=time.perf_counter()-t
    if method=="frequency": return dict(frequency=(freq,ft,0))
    result={"frequency":(freq,ft,0)} if method=="all" else {}
    if method in ("all","hill"):
        t=time.perf_counter(); hill,h=search(False); result["hill"]=(hill,time.perf_counter()-t,h)
    if method in ("all","annealing"):
        t=time.perf_counter(); anneal,a=search(True); result["annealing"]=(anneal,time.perf_counter()-t,a)
    return result
def worker(task):
    r,seed,steps,restarts,method=task
    results=solve(r['ciphertext'],seed,steps,restarts,method)
    return dict(source_index=r['source_index'],length=len(r['reference']),methods={k:dict(prediction=p,seconds=t,evaluations=e,metrics=metrics(r['reference'],p)) for k,(p,t,e) in results.items()})
def read(p):return [json.loads(l) for l in Path(p).read_text(encoding='utf8').splitlines() if l.strip()]
def agg(ms):return dict(macro_letter=sum(m['letter_accuracy'] for m in ms)/len(ms),micro_letter=1-sum(m['letter_errors'] for m in ms)/max(1,sum(m['reference_letters'] for m in ms)),word=sum(m['word_accuracy'] for m in ms)/len(ms),exact=sum(m['exact'] for m in ms)/len(ms))
def atomic_json(path, data):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf8') as f:
        json.dump(data,f,indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def recover(path):
    results=[]
    with path.open('r+b') as f:
        while True:
            offset=f.tell(); line=f.readline()
            if not line: break
            if not line.endswith(b'\n'):
                f.seek(offset); f.truncate(); f.flush(); os.fsync(f.fileno()); break
            results.append(json.loads(line))
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',default='evaluation/results/full-benchmark-v4-fp32.jsonl');p.add_argument('--v6',default='evaluation/results/replay-v6.jsonl');p.add_argument('--name',default='classical-smoke');p.add_argument('--limit',type=int,default=20);p.add_argument('--steps',type=int,default=2000);p.add_argument('--restarts',type=int,default=3);p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=299);p.add_argument('--resume',action='store_true');p.add_argument('--method',choices=('all','frequency','hill','annealing'),default='all');a=p.parse_args()
    methods=('frequency','hill','annealing') if a.method=='all' else (a.method,)
    if min(a.steps,a.restarts,a.workers)<1 or a.limit<0: p.error('invalid budget')
    rows=read(a.input); v6=read(a.v6); lookup={r['source_index']:r for r in v6}
    if len(lookup)!=len(v6) or len({r['source_index'] for r in rows})!=len(rows) or set(lookup)!={r['source_index'] for r in rows}:raise ValueError('sample mismatch')
    if a.limit and a.limit<len(rows):
        ordered=sorted(rows,key=lambda r:(len(r['reference']),r['source_index']));rows=[ordered[(2*i+1)*len(ordered)//(2*a.limit)] for i in range(a.limit)]
    for r in rows:
        b=lookup[r['source_index']]
        if decode(r['ciphertext'],b['mapping'])!=b['optimized'] or metrics(r['reference'],b['optimized'])!=b['metrics']:raise ValueError('V6 mismatch')
    out=Path('evaluation/results')/(a.name+'.jsonl');out.parent.mkdir(parents=True,exist_ok=True)
    meta={k:v for k,v in vars(a).items() if k not in ('resume','workers')}|{'sample_ids':[r['source_index'] for r in rows],'input_sha256':hashlib.sha256(Path(a.input).read_bytes()).hexdigest(),'v6_sha256':hashlib.sha256(Path(a.v6).read_bytes()).hexdigest(),'scorer_sha256':hashlib.sha256(Path(__file__).with_name('sherlock_optimizer.py').read_bytes()).hexdigest()}
    if not rows: raise ValueError('empty dataset')
    for name in (Path(__file__).name,'sherlock_linguistic.py','replay_sherlock_v5.py'):
        meta[name+'_sha256']=hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    manifest=out.with_suffix('.manifest.json')
    if a.resume:
        if not manifest.exists(): raise FileNotFoundError(manifest)
        if json.loads(manifest.read_text(encoding='utf8'))!=meta:
            raise ValueError('Resume manifest mismatch; use original settings and files')
        results=recover(out) if out.exists() else []
    else:
        if out.exists() or manifest.exists(): raise FileExistsError(out)
        atomic_json(manifest,meta); results=[]
    expected={r['source_index']:r for r in rows}; done=set()
    for r in results:
        sid=r['source_index']
        if sid in done or sid not in expected or r['length']!=len(expected[sid]['reference']):
            raise ValueError('Invalid saved sample')
        if set(r['methods'])!=set(methods): raise ValueError('Invalid methods')
        for m in r['methods'].values():
            if metrics(expected[sid]['reference'],m['prediction'])!=m['metrics']: raise ValueError('Saved metrics mismatch')
        done.add(sid)
    start=time.perf_counter(); initial=len(done)
    tasks=[(r,a.seed+i,a.steps,a.restarts,a.method) for i,r in enumerate(rows) if r['source_index'] not in done]
    print(f'Recovered {initial}/{len(rows)}; remaining {len(tasks)}',flush=True)
    if tasks and a.method=='frequency':
        with out.open('a',encoding='utf8') as f:
            for task in tasks:
                r=worker(task); f.write(json.dumps(r,ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno()); results.append(r)
                if len(results)%100==0 or len(results)==len(rows): print(f'{len(results)}/{len(rows)}',flush=True)
    elif tasks:
        with out.open('a',encoding='utf8') as f, ProcessPoolExecutor(max_workers=a.workers,initializer=language_model) as pool:
            futures=[pool.submit(worker,t) for t in tasks]
            for future in as_completed(futures):
                r=future.result(); f.write(json.dumps(r,ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno()); results.append(r)
                n=len(results); elapsed=time.perf_counter()-start
                eta=elapsed/(n-initial)*(len(rows)-n)
                print(f'{n}/{len(rows)} | session {elapsed:.1f}s | ETA {eta/60:.1f} min',flush=True)
    order={r['source_index']:i for i,r in enumerate(rows)}
    results.sort(key=lambda r:order[r['source_index']])
    def report(rs):
        result={'samples':len(rs),'v6':agg([lookup[r['source_index']]['metrics'] for r in rs])}
        for k in methods:
            result[k]=agg([r['methods'][k]['metrics'] for r in rs])|{'mean_seconds':sum(r['methods'][k]['seconds'] for r in rs)/len(rs),'evaluations':sum(r['methods'][k]['evaluations'] for r in rs)}
        return result
    groups=defaultdict(list)
    for r in results:groups[next((str(b) for b in (25,50,100,250,500,1000,2000,5000,10000) if r['length']<=b),'10000+')].append(r)
    summary={'overall':report(results),'by_length':{k:report(v) for k,v in groups.items()},'session_wall_seconds':time.perf_counter()-start,'resumed_samples':initial,'timing_note':'Per-method worker wall time excludes scorer initialization; parallel CPU contention affects timing.'}
    atomic_json(out.with_suffix('.summary.json'),summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
