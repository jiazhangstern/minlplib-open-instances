"""Second, independent coverage check of a finished pass (shares no code with ctree.py or covct.py).   python count_parts.py T FILE.jsonl[.xz] [FIRST.jsonl]
Every plan answers every yes/no question in one way.  A closed part = the plans with certain answers, with a bound of at most the target +.02.  The pass is complete if EVERY combination of answers to all questions lies in a closed part.
This is decided by case distinction over the closed parts alone (a tautology test); the order in which the solver asked the questions is not used.  A gap is printed as answers that no closed part covers.  Then a control: with any single needed part removed the test must fail."""
import sys,json,lzma
from collections import Counter
sys.setrecursionlimit(20000); op=lambda f: lzma.open(f,'rt') if f.endswith('.xz') else open(f)
T=int(sys.argv[1]); L=[json.loads(l) for l in op(sys.argv[2])]; cut=L[0]['cut']; D={}
for r in L[1:]:
    if r['T']==[T,T] and (r['st']=='Infeasible' or r['st']=='Cutoff' and r['ub']<=cut+.02): D[frozenset(tuple(a.rsplit('=',1)) for a in r['p'].split())]=r
def gap(parts,used,path=()):
    """parts: (remaining answers, original part), all compatible with path.  None if they cover everything, else a combination of answers that is not covered"""
    for rest,p in parts:
        if not rest: used.add(p); return None
    if not parts: return path
    v=Counter(k for rest,p in parts for k,c in rest).most_common(1)[0][0]
    for c in '01':
        o='1' if c=='0' else '0'; g=gap([(rest-{(v,c)},p) for rest,p in parts if (v,o) not in rest],used,path+((v,c),))
        if g is not None: return g
    return None
U=set(); g=gap([(p,p) for p in D],U); R=[D[p] for p in U]
print('closed parts',len(D),'needed at most',len(U),'| largest bound %.4f'%max(r['ub'] for r in R if r['st']=='Cutoff'),'target %.2f'%cut,'infeasible',sum(r['st']=='Infeasible' for r in R),'%.2f hours'%(sum(r['t'] for r in R)/3600),'seeds',min(r['seed'] for r in R),'to',max(r['seed'] for r in R))
print('COMPLETE' if g is None else 'NOT COMPLETE, not covered: '+' '.join('%s=%s'%a for a in g))
if g is None:
    import random; random.seed(1); K=random.sample(sorted(U,key=sorted),min(40,len(U))); n=0; must=0
    for p in K:
        h=gap([(q,q) for q in D if q!=p],set()); d=dict(h or ()); n+=h is not None; assert h is None or all(d.get(k,c)==c for k,c in p),'gap outside the removed part'
    print('control: one of %d random needed parts removed at a time: refused %d times, else covered by leftover parts'%(len(K),n))
if len(sys.argv)>3: S={r['seed'] for r in (json.loads(l) for l in op(sys.argv[3])) if 'seed' in r}; print('seeds shared with the first pass',len(S&{r['seed'] for r in R}))
