import argparse,json,time,hashlib
from pathlib import Path
from replay_sherlock_v5 import metrics
from sherlock_linguistic import decode
from sherlock_optimizer import optimize

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',default='evaluation/results/full-benchmark-v4-fp32.jsonl');p.add_argument('--v5',default='evaluation/results/replay-v5.jsonl');p.add_argument('--output',default='evaluation/results/replay-v6.jsonl');p.add_argument('--limit',type=int,default=0);p.add_argument('--threshold',type=float,default=5);p.add_argument('--penalty',type=float,default=2);a=p.parse_args()
    def read(path):return [json.loads(l) for l in Path(path).read_text(encoding='utf8').splitlines() if l.strip()]
    rows=read(a.input);prev=read(a.v5);lookup={r['source_index']:r for r in prev}
    if len(lookup)!=len(prev) or len({r['source_index'] for r in rows})!=len(rows) or set(lookup)!={r['source_index'] for r in rows}:raise ValueError('V4/V5 sample mismatch')
    rows=rows[:a.limit] if a.limit else rows
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);start=time.perf_counter();stats=[]
    with out.open('x',encoding='utf8') as f:
        for i,r in enumerate(rows,1):
            b=lookup[r['source_index']];c=r['ciphertext'];ref=r['reference']
            if decode(c,b['mapping'])!=b['linguistic'] or metrics(ref,b['linguistic'])!=b['metrics']:raise ValueError('V5 record mismatch')
            m,changes=optimize(c,b['mapping'],r.get('agreement'),a.threshold,a.penalty)
            pred=decode(c,m);v=metrics(ref,pred);stats.append((b['metrics'],v))
            f.write(json.dumps(dict(source_index=r['source_index'],mapping=m,changes=changes,optimized=pred,metrics=v),ensure_ascii=False)+'\n')
            if i%100==0 or i==len(rows):print(f'{i}/{len(rows)}',flush=True)
    def agg(ms):return dict(macro_letter=sum(m['letter_accuracy'] for m in ms)/len(ms),micro_letter=1-sum(m['letter_errors'] for m in ms)/max(1,sum(m['reference_letters'] for m in ms)),word=sum(m['word_accuracy'] for m in ms)/len(ms),exact=sum(m['exact'] for m in ms)/len(ms))
    report=dict(samples=len(stats),v5=agg([b for b,v in stats]),v6=agg([v for b,v in stats]),improved=sum(v['letter_errors']<b['letter_errors'] for b,v in stats),worse=sum(v['letter_errors']>b['letter_errors'] for b,v in stats),perfect_gained=sum(v['exact'] and not b['exact'] for b,v in stats),perfect_lost=sum(b['exact'] and not v['exact'] for b,v in stats),seconds=time.perf_counter()-start,threshold=a.threshold,penalty=a.penalty)
    out.with_suffix('.summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
