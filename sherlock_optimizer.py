"""V6 bounded substitution search. No reference plaintext or true key is used."""
import math,re,string
from collections import Counter,defaultdict
from functools import lru_cache
ABC=string.ascii_uppercase
@lru_cache(maxsize=1)
def language_model():
    from wordfreq import top_n_list,zipf_frequency
    grams=Counter(); contexts=Counter()
    for word in top_n_list('en',50000):
        w=word.upper()
        if not re.fullmatch('[A-Z]+',w):continue
        weight=10**(zipf_frequency(word,'en')-3)
        s='^^'+w+'$'
        for i in range(2,len(s)):
            grams[s[i-2:i+1]]+=weight;contexts[s[i-2:i]]+=weight
    return grams,contexts
@lru_cache(maxsize=250000)
def word_score(w):
    from wordfreq import zipf_frequency
    grams,contexts=language_model()
    s='^^'+w+'$'
    char=sum(math.log((grams[s[i-2:i+1]]+.1)/(contexts[s[i-2:i]]+2.8)) for i in range(2,len(s)))
    freq=zipf_frequency(w.lower(),'en') if '?' not in w else 0
    return 2.0*freq + .25*char - 1.5*w.count('?')

def optimize(cipher,mapping,agreement=None,threshold=5.0,penalty=2.0,max_rounds=3):
    original=dict(mapping)
    if len(cipher)>500 or len(cipher)<25:return original,[]
    inv={c:p for p,c in original.items() if c in ABC}
    tokens=Counter(re.findall('[A-Z]+',cipher.upper()))
    active=sorted(set(''.join(tokens)))
    if not active:return original,[]
    # Include unused plaintext letters as candidate replacements; keep bijection.
    current={c:inv.get(c,'?') for c in active}
    initial=dict(current)
    index={c:[w for w in tokens if c in w] for c in active}
    def score(w,m):return tokens[w]*word_score(''.join(m[c] for c in w))
    scores={w:score(w,current) for w in tokens}
    def cost(c,p):return (0 if p==initial[c] else penalty*(1 if initial[c]=='?' else 1+max(0,agreement or 0)))
    changes=[]
    for _ in range(max_rounds):
        best=None; best_gain=threshold
        free=sorted(set(ABC)-set(current.values()))
        candidates=[(a,b,current[b],current[a]) for i,a in enumerate(active) for b in active[i+1:] if current[a]!=current[b]]
        candidates += [(a,None,p,None) for a in active for p in free]
        for a,b,pa,pb in candidates:
            olda=current[a];oldb=current[b] if b else None
            affected=set(index[a]);affected.update(index[b] if b else [])
            current[a]=pa
            if b:current[b]=pb
            new={w:score(w,current) for w in affected}
            gain=sum(new[w]-scores[w] for w in affected)-cost(a,pa)+cost(a,olda)
            if b:gain+=cost(b,oldb)-cost(b,pb)
            current[a]=olda
            if b:current[b]=oldb
            if gain>best_gain:best_gain=gain;best=(a,b,pa,pb,new)
        if best is None:break
        a,b,pa,pb,new=best;current[a]=pa
        if b:current[b]=pb
        scores.update(new);changes.append(dict(cipher=a,other=b,plain=pa,other_plain=pb,gain=best_gain))
    if not changes:return original,[]
    result={p:'?' for p in ABC}
    for c,p in current.items():
        if p in ABC:result[p]=c
    # Preserve assignments for unobserved ciphertext letters if still compatible.
    for p,c in original.items():
        if c in ABC and c not in active and result[p]=='?':result[p]=c
    return result,changes
