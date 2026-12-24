import argparse,json,sys,re,time
from pathlib import Path
from rapidfuzz.distance import Levenshtein
from sherlock_linguistic import complete,decode

def metrics(ref,pred):
    x,y=[re.sub('[^A-Z?]','',s.upper()) for s in (ref,pred)]; e=Levenshtein.distance(x,y)
    a,b=ref.upper().split(),pred.upper().split()
    return dict(letter_accuracy=max(0,1-e/max(1,len(x))),word_accuracy=max(0,1-Levenshtein.distance(a,b)/max(1,len(a))),exact=ref==pred,letter_errors=e,reference_letters=len(x))
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',default='evaluation/results/full-benchmark-v4-fp32.jsonl');p.add_argument('--output',default='evaluation/results/replay-v5.jsonl');p.add_argument('--limit',type=int,default=0);a=p.parse_args()
    rows=[json.loads(l) for l in Path(a.input).read_text(encoding='utf8').splitlines() if l.strip()];rows=rows[:a.limit] if a.limit else rows
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);start=time.perf_counter();stats=[]
    with out.open('x',encoding='utf8') as f:
        for i,r in enumerate(rows,1):
            m,added=complete(r['ciphertext'],r['mapping']);pred=decode(r['ciphertext'],m);v=metrics(r['reference'],pred);b=r['statistical_metrics'];stats.append((b,v))
            f.write(json.dumps(dict(source_index=r['source_index'],mapping=m,additions=added,linguistic=pred,metrics=v),ensure_ascii=False)+'\n')
            if i%100==0:print(f'{i}/{len(rows)}',flush=True)
    def agg(ms):return dict(macro_letter=sum(m['letter_accuracy'] for m in ms)/len(ms),micro_letter=1-sum(m['letter_errors'] for m in ms)/max(1,sum(m['reference_letters'] for m in ms)),word=sum(m['word_accuracy'] for m in ms)/len(ms),exact=sum(m['exact'] for m in ms)/len(ms))
    report=dict(samples=len(stats),v4=agg([b for b,v in stats]),v5=agg([v for b,v in stats]),improved=sum(v['letter_errors']<b['letter_errors'] for b,v in stats),worse=sum(v['letter_errors']>b['letter_errors'] for b,v in stats),seconds=time.perf_counter()-start)
    out.with_suffix('.summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
