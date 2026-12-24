from nl import *
from itertools import combinations
import sys
def spin(p):            # b=(1+s)/2 -> multilinear spin polynomial (exact rationals via ints/2^k)
    from fractions import Fraction as F
    r={}
    for t,c in p.items():
        t=tuple(sorted(set(t))); c=F(c).limit_denominator(10**6)/2**len(t)
        for k in range(len(t)+1):
            for s in combinations(t,k): r[s]=r.get(s,0)+c
    return {k:v for k,v in r.items() if v}
def bern(N,R):
    r={}
    for i in range(N-R+1):
        for k in range(1,R):
            pr=[(j,j+k) for j in range(i,i+R-k)]
            for a in pr:
                for b in pr:
                    t={}
                    for q in a+b: t[q]=t.get(q,0)+1
                    m=tuple(sorted(q for q in t if t[q]%2)); r[m]=r.get(m,0)+1
    return r
import sys as _s
d=opennc(); d=d[d.fam=="autocorr_bern"].iloc[int(_s.argv[1])::5]
for _,row in d.iterrows():
    n=row['name']; P=read(n); N,R=[int(re.sub(r'\D','',s)) for s in n.replace('autocorr_bern','').split('-')]
    if len(P.g)==1:      # objvar with single constraint
        j=next(iter(P.g)); p=full_poly(P,0); c=p.pop((j,)); q={k:-v/c for k,v in p.items()}
        q[()]=q.get((),0)+ (P.cl[0] if P.cl[0]>-1e300 else P.cu[0])/c
    s=spin(q); b=bern(N,R)
    idx=sorted({i for k in s for i in k}); mp={v:i for i,v in enumerate(idx)}
    s={tuple(sorted(mp[i] for i in k)):v for k,v in s.items()}
    ks=[k for k in b if k]; ratios={s.get(k,0)/b[k] for k in ks}; extra=[k for k in s if k and k not in b]
    print(n,'N',N,'R',R,'nb',len(idx),'ratio',[str(x) for x in list(ratios)[:3]],'extra',len(extra),'const',s.get((),0),'bern const',b.get((),0),'fixed',sum(P.lb[j]==P.ub[j] for j in P.int),'db',row.dualbound,'pb',row.primalbound,flush=True)
