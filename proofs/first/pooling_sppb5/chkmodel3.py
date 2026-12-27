"""The relaxation used in the proof follows from each of the three original files (pooling_sppb5pq, tp, stp), row by row.
From the file alone: product rows w = u*v, linear rows in the flows (w pooled, z direct), all variables >= 0.  Shown for every file:
 1. every pooled flow w has a pool (its capacity row), a source and a terminal (its supply and demand row), one each; every direct flow has one source and one terminal;
 2. w = u*v where u depends only on (pool, source) and v only on (pool, terminal): the flows of a pool are x_i*y_t with sum x = 1, y >= 0, and sum y <= capacity <= 186;
 3. every row of the blending LP is a row of the file (same coefficients for all pools, same right-hand side), and the objective is the same.
The rows used are a subset of the rows of the file, so every feasible point of the file is a feasible point of the relaxation with the same value.     chkmodel3.py"""
from bbc import *
import nl
g=Agg(); M=g.M.tocsr().toarray(); nS,nT=g.a.nS,g.a.nT; kp={g.P[k]:k for k in range(g.nf)}; kz={g.P[k]:k for k in range(g.nf,g.n)}
for ver in ('pq','tp','stp'):
    P=nl.read('pooling_sppb5'+ver); assert P.sense=='min' and all(l>=0 for l in P.lb); prod={}; lin=[]; one=0
    for k in range(P.m):
        q=nl.full_poly(P,k); two=[t for t in q if len(t)==2]
        if two:
            (t2,),(t1,)=two,[t for t in q if len(t)==1]; assert len(q)==2 and P.cl[k]==P.cu[k]==0 and q[t1]*q[t2]==-1. and abs(q[t1])==1. and t2[0]!=t2[1]; prod.setdefault(t1[0],[]).append(t2)
        else:
            assert all(len(t)==1 for t in q); r={t[0]:c for t,c in q.items()}
            if P.cl[k]==P.cu[k]: assert P.cu[k]==1.; one+=1
            else: assert P.cl[k]==-np.inf; lin.append((r,float(P.cu[k])))
    W=set(prod); fac={v for L in prod.values() for t in L for v in t}; F=[v for v in range(P.n) if v not in fac]; assert W<=set(F); Z=[v for v in F if v not in W]; ones=[(r,u) for r,u in lin if u>0]; assert all(set(r)<=set(F) for r,_ in lin) and all(c==1. for r,_ in ones for c in r.values())
    prow=[(r,u) for r,u in ones if set(r)<=W]; rest=[(r,u) for r,u in ones if not set(r)<=W]; pool={}
    for l,(r,u) in enumerate(prow):
        assert u<=186.
        for v in r: assert v not in pool; pool[v]=l
    assert set(pool)==W and len(prow)==17 and len(rest)==nS+nT; src={}; ter={}
    for i,(r,u) in enumerate(rest[:nS]):
        for v in r: assert v not in src; src[v]=i
    for t,(r,u) in enumerate(rest[nS:]):
        for v in r: assert v not in ter; ter[v]=t
    assert set(src)==set(ter)==set(F); nset=len(next(iter(prod.values()))); assert all(len(L)==nset for L in prod.values()); used=None
    for s_ in range(nset):          # one of the product rows of every flow is enough
        A={}; B={}; ok=True; us={}; ut={}          # sources and terminals that a factor is used with
        for w,L in prod.items():
            for f in L[s_]: us.setdefault(f,set()).add((pool[w],src[w])); ut.setdefault(f,set()).add((pool[w],ter[w]))
        for w,L in prod.items():
            u,v=L[s_]; c=[(x,y) for x,y in ((u,v),(v,u)) if len(us[x])==1 and len(ut[y])==1]; ok&=len(c)>=1
            if c: x,y=c[0]; A[x]=(pool[w],src[w]); B[y]=(pool[w],ter[w])
        ok&=not set(A)&set(B)
        if ok and len(set(A.values()))==len(A) and len(set(B.values()))==len(B): used=(s_,len(A),len(B)); break
    assert used is not None,'the flows of a pool are not a product of a source part and a terminal part'
    col={w:kp[(src[w],ter[w])] for w in W}; [col.__setitem__(z,kz[(src[z],ter[z])]) for z in Z]; assert len({col[z] for z in Z})==len(Z); assert len({(pool[w],src[w],ter[w]) for w in W})==len(W); arr=np.array([col[v] for v in F])
    def agg(r):
        x=np.full(g.n,np.nan)
        for v in F:
            c=r.get(v,0.); k=col[v]; assert np.isnan(x[k]) or x[k]==c,'coefficient depends on the pool'; x[k]=c
        return np.nan_to_num(x)
    ob=nl.full_poly(P); assert all(len(t)==1 for t in ob); O={t[0]:c for t,c in ob.items()}; assert set(O)<=set(F); dc=abs(agg(O)-g.c).max(); use=rest+[(r,u) for r,u in lin if u==0.]; AA=np.array([agg(r) for r,u in use]); UU=np.array([u for r,u in use]); worst=0.; hit=set()
    for r in range(M.shape[0]): e=abs(AA-M[r]).max(1)+1e3*abs(UU-g.u[r]); j=int(e.argmin()); worst=max(worst,e[j]); hit.add(j)
    assert worst<=1e-12 and dc<=1e-9 and set(col.values())==set(range(g.n)); print('pooling_sppb5'+ver,'| pooled flows',len(W),'direct',len(Z),'pools',len(prow),'largest capacity',max(u for _,u in prow),'| source parts',used[1],'terminal parts',used[2],'(product set %d of %d)'%(used[0]+1,nset),'| rows of the blending LP',M.shape[0],'found, largest difference %.1e'%worst,', objective %.1e'%dc,flush=True)
print('OK')
