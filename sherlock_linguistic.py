"""Conservative global completion; no reference plaintext used."""
import re,string,itertools,math
from collections import Counter,defaultdict
from functools import lru_cache
ABC=string.ascii_uppercase
@lru_cache(maxsize=1)
def dictionary():
    from wordfreq import top_n_list, zipf_frequency
    index=defaultdict(list)
    for w in top_n_list('en',100000):
        w=w.upper()
        if re.fullmatch('[A-Z]+',w): index[len(w)].append((w,zipf_frequency(w.lower(),'en')))
    return index

def complete(cipher,mapping):
    mapping=dict(mapping); inv={c:p for p,c in mapping.items() if c in ABC}
    missing=set(re.findall('[A-Z]',cipher.upper()))-inv.keys()
    free=set(ABC)-set(inv.values())
    evidence=defaultdict(Counter)
    if not missing:return mapping,[]
    for token,n in Counter(re.findall('[A-Z]+',cipher.upper())).items():
        unknown=set(token)&missing
        if not unknown or len(token)<3:continue
        pattern=''.join(inv.get(c,'['+''.join(sorted(free))+']') for c in token)
        rx=re.compile(pattern)
        candidates=[]
        for word,freq in dictionary().get(len(token),[]):
            if not rx.fullmatch(word):continue
            pairs=dict(zip(token,word))
            if len(pairs)!=len(set(token)) or len(set(pairs.values()))!=len(pairs) or any(pairs[c]!=p for c,p in zip(token,word)):continue
            candidates.append((pairs,freq))
        if not candidates:continue
        best=max(f for _,f in candidates)
        plausible=[p for p,f in candidates if f>=best-1.0]
        for c in unknown:
            choices={p[c] for p in plausible}
            if len(choices)==1:evidence[c][next(iter(choices))]+=min(n,3)
    additions=[]
    for c in sorted(missing):
        ranked=evidence[c].most_common()
        if ranked and ranked[0][1]>=2 and (len(ranked)==1 or ranked[0][1]>=3*ranked[1][1]):
            p,s=ranked[0]; additions.append((c,p,s))
    accepted=[]
    for c,p,s in sorted(additions,key=lambda x:(-x[2],x[0])):
        if p in free and sum(q==p for _,q,_ in additions)==1:
            mapping[p]=c;free.remove(p);accepted.append({'cipher':c,'plain':p,'support':s})
    return mapping,accepted

def decode(cipher,mapping):
    inv={c:p for p,c in mapping.items() if c in ABC}
    return ''.join((inv.get(c.upper(),'?') if c.isupper() else inv.get(c.upper(),'?').lower()) if c.upper() in ABC else c for c in cipher)
