"""Reserve a reproducible, plaintext-deduplicated SHERLOCK evaluation set."""
import argparse, hashlib, json, random, re
from pathlib import Path


def rows(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def fingerprint(text):
    return hashlib.sha256(re.sub('[^A-Z]', '', text.upper()).encode()).digest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--samples', type=int, default=2000)
    p.add_argument('--last-exposed-step', type=int, default=41316)
    args = p.parse_args()
    root = args.root.resolve()
    data = root / 'pilot/data'
    run = root / 'full-continuation'
    config = json.loads((run/'config.json').read_text(encoding='utf-8'))
    if (config['batch'], config['shuffle_seed'], config['train_split'], config['steps']) != (4,299,'train_remaining',149365):
        raise SystemExit('Unexpected training configuration; stop and inspect.')
    source = data/'train_remaining.jsonl'
    prior = [data/f'{name}.jsonl' for name in ('train','train_additional_90k','validation','test')]
    missing = [str(x) for x in [source,*prior] if not x.is_file()]
    if missing:
        raise SystemExit('Missing required datasets:\n'+'\n'.join(missing)+'\nRestore missing original JSONL files before proceeding.')
    log_max = max(r['step'] for r in rows(run/'training.jsonl'))
    cutoff = max(log_max+1,args.last_exposed_step)
    n = sum(1 for _ in rows(source))
    if n != 597458 or cutoff*4 >= n:
        raise SystemExit('Unexpected dataset size or cutoff.')
    order = list(range(n)); random.Random(299).shuffle(order)
    exposed = set(order[:cutoff*4]); del order
    blocked = set()
    for path in prior:
        for r in rows(path): blocked.add(fingerprint(r['target']))
    for i,r in enumerate(rows(source)):
        if i in exposed: blocked.add(fingerprint(r['target']))
    candidates = []
    seen = set()
    for i,r in enumerate(rows(source)):
        if i in exposed: continue
        key = fingerprint(r['target'])
        if key in blocked or key in seen: continue
        if not re.search('[A-Za-z]',r['target']): continue
        seen.add(key); candidates.append(i)
    if len(candidates)<args.samples: raise SystemExit('Not enough eligible samples.')
    selected = set(random.Random(20261222).sample(candidates,args.samples))
    out = root/'evaluation/data'; out.mkdir(parents=True,exist_ok=True)
    dest = out/'unused_test.jsonl'; audit_path = out/'dataset_audit.json'
    if dest.exists() or audit_path.exists(): raise SystemExit('Evaluation output already exists; refusing overwrite.')
    lengths = {}; reserved = []
    with dest.open('x',encoding='utf-8') as f:
        for i,r in enumerate(rows(source)):
            if i not in selected: continue
            length = len(r['target']); bucket = next((str(b) for b in (25,50,100,250,500,1000,2000) if length<=b), '2000+')
            lengths[bucket] = lengths.get(bucket,0)+1
            f.write(json.dumps({'source_index':i,'input':r['input'],'target':r['target']},ensure_ascii=False)+'\n')
            reserved.append(i)
    audit = dict(total_rows=n,last_logged_step=log_max,excluded_through_step=cutoff,excluded_rows=len(exposed),unused_before_dedup=n-len(exposed),eligible_unique_rows=len(candidates),test_rows=len(reserved),length_upper_bound_counts=lengths,shuffle_seed=299,selection_seed=20261222,reserved_zero_based_indices=reserved,source_sha256=hashlib.file_digest(source.open('rb'),'sha256').hexdigest(),prior_files=[str(x) for x in prior],limitations='Exact normalized plaintext matching only; assumes unchanged dataset order and historical runs followed supplied scripts. Unlogged exposure beyond cutoff cannot be ruled out. Reserve these rows and plaintext duplicates from future training.')
    audit_path.write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in audit.items() if k!='reserved_zero_based_indices'},indent=2))
    print('Saved:',dest,'\nAudit:',audit_path)

if __name__=='__main__': main()
