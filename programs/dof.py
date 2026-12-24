"""for each open model: after choosing d free variables greedily, how many equality rows determine the rest one at a time (each row leaving a single unknown)?  prints the d found"""
from wno import *; import sys,re,collections
def run(nm):
    P=read(nm); R=[rowvars(P,k) for k in range(P.m)]; eq=[k for k in range(P.m) if P.cl[k]==P.cu[k]]; vr=collections.defaultdict(list)
    for k in eq:
        for j in R[k]: vr[j].append(k)
    un={k:len(R[k]) for k in eq}; known=set(); free=[]; from collections import deque; q=deque(k for k in eq if un[k]==1)
    def add(j):
        known.add(j)
        for k in vr[j]:
            un[k]-=1
            if un[k]==1: q.append(k)
    def prop():
        while q:
            k=q.popleft()
            if un[k]!=1: continue
            add(next(j for j in R[k] if j not in known))
    prop()
    while len(known)<P.n:
        rk=[k for k in eq if un[k]>1]
        if not rk: free+= [j for j in range(P.n) if j not in known]; break
        k=min(rk,key=lambda k:un[k]); j=max((j for j in R[k] if j not in known),key=lambda j:sum(1 for k in vr[j] if un[k]>1)); free.append(j); add(j); prop()
    return P.n,P.m,len(eq),len(free),sum(1 for k in eq if un[k]==0)-(P.n-len(free)),len(P.int)
for l in open('runs/targets.txt'):
    p=l.split()
    if len(p)<4 or not re.match(r'n\d+$',p[1]) or int(p[1][1:])>2500: continue
    try: n,m,e,f,ex,b=run(p[0])
    except Exception as x: print(p[0],type(x).__name__); continue
    if f<=60: print('%-32s n%d m%d eq%d free<=%d leftover-rows %d int %d'%(p[0],n,m,e,f,ex,b))
