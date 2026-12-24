"""camshape: with q_i=r_i/r_{i-1}, the convexity row is r_{i+1}<=r_i/(c-q_i) (increasing in q_i), plus r_{i+1}<=r_i+a and r<=2.
The greedy profile R_{i+1}=min(2, R_i+a, R_i/(c-q_i)) dominates every feasible r pointwise IF its active pieces come in the order
curvature* -> slope* -> cap* : in the curvature phase q_R is maximal by induction, so R is; afterwards R_{i+1}=R_i+a or 2 dominates trivially.
All model data are read from the .nl file; evaluated in 60-digit arithmetic, bound rounded outward."""
from ledger import *; import mpmath as mp; mp.mp.dps=60
def run(nm):
    P=read(nm); T_=table().set_index('name'); d={v for k in range(P.m) for v in P.J[k] if P.lb[v]<0}
    q3=[];link=[];one=[]
    for k in range(P.m):
        p=full_poly(P,k)
        if any(len(t)==2 for t in p): (q3 if len({v for t in p for v in t})==3 else one).append((k,p))
        else: link.append((k,p))
    # order the chain from the 3-term rows: -x_a x_b - x_b x_c + c x_a x_c <= 0
    nb={}; mid={}; C=set()
    for k,p in q3:
        pos=[t for t,c in p.items() if c>0]; assert len(pos)==1 and len(p)==3 and P.cu[k]==0; C.add(p[pos[0]]); a,c=pos[0]; b=({v for t in p for v in t}-{a,c}).pop()
        assert all(p[tuple(sorted(t))]==-1 for t in ((a,b),(b,c))); mid[b]=(a,c); nb.setdefault(a,set()).add(b); nb.setdefault(c,set()).add(b); nb.setdefault(b,set()).update((a,c))
    assert len(C)==1; c=mp.mpf(C.pop()); ends=[v for v in nb if len(nb[v])==1]; st=min(ends,key=lambda v:P.ub[v]); ch=[st]; 
    while len(ch)<len(nb): ch.append(next(v for v in nb[ch[-1]] if v not in ch))
    n=len(ch); assert n==len(mid)+2
    # slope rows  +-(x_i - x_{i+1}) +- d = 0 with d in [-a_i,a_i] (or free)
    A=[None]*(n-1); pos={v:i for i,v in enumerate(ch)}
    for k,p in link:
        assert P.cl[k]==P.cu[k]==0 and len(p)==3 and all(abs(c_)==1 and len(t)==1 for t,c_ in p.items())
        r=[t[0] for t in p if t[0] in pos]; v=[t[0] for t in p if t[0] not in pos]; assert len(v)==1 and len(r)==2 and p[(r[0],)]==-p[(r[1],)]
        i=min(pos[r[0]],pos[r[1]]); assert abs(pos[r[0]]-pos[r[1]])==1 and P.lb[v[0]]==-P.ub[v[0]]; A[i]=mp.mpf(P.ub[v[0]])
    assert all(x is not None for x in A)
    w={P.g.get(v,0.) for v in ch}; assert len(w)==1 and set(P.g)<=set(ch) and not full_poly(P).get((),0) ; w=mp.mpf(w.pop()); assert w<0 and P.sense=='min'
    fr=[p for k,p in one if {v for t in p for v in t}=={ch[0],ch[1]}]; assert len(fr)==1 and all(P.lb[v]>=1 for v in ch)
    p=fr[0]; key=tuple(sorted((ch[0],ch[1]))); assert p[key]==-1 and p[(ch[0],)]==-1 and mp.mpf(p[(ch[1],)])==c and len(p)==3      # r2 (c-r1) <= r1
    # dominance recursion
    R=[mp.mpf(P.ub[ch[0]])]; ph=['first']; q=R[0]; curv=True
    for i in range(n-1):
        cand={'cap':mp.mpf(P.ub[ch[i+1]]),'slope':R[i]+A[i],'curv':R[i]/(c-q) if c-q>0 else mp.inf}; t=min(cand,key=lambda k_:cand[k_])
        if t=='curv': assert curv,('curvature active after another phase',i)
        else: curv=False
        ph.append(t); R.append(cand[t]); q=R[i+1]/R[i]
    x=np.zeros(P.n); 
    for v,r in zip(ch,R): x[v]=float(r)
    for k,p in link:
        v=[t[0] for t in p if t[0] not in pos][0]; x[v]=-sum(c_*x[t[0]] for t,c_ in p.items() if t[0]!=v)/p[(v,)]
    dual=w*sum(R); dual=float(dual)-1e-13*abs(float(dual)); from collections import Counter
    order=[k_ for i,k_ in enumerate(ph) if i==0 or ph[i-1]!=k_]
    r=rec(nm,dual,'rigorous','greedy profile dominates every feasible profile pointwise (dominance conditions checked at each step, 60 digits)',x=x,optimal=True)
    print(nm,'n',n,order,dict(Counter(ph)),'dual',dual,'primal',r['new_primal'],'viol %.1e'%r['viol'],'listed',r['listed_dual'],r['listed_primal'],'gap %.1e'%r['relgap'],flush=True)
if __name__=='__main__':
    for nm in sys.argv[1:] or ['camshape100','camshape200','camshape400','camshape800']: run(nm)
