"""The relaxation used in the proof follows from each of the three original files (pooling_spp<b>pq, tp, stp), row by row, and writes net_<b>.json (source, pool, terminal of every flow, capacities) for vtree.py.     chkmodel_spp.py INST
From the file alone: product rows w=u*v, linear rows, all variables >=0.  Shown for every file: every pooled flow w has one pool (capacity row), one source and one terminal (supply and demand row), every direct flow one source and one terminal;
Pools are the groups of pooled flows that share factors, and the capacity row of a pool is the one row with exactly its flows;
w=u*v with u depending only on (pool,source) and v only on (pool,terminal), and the parts u of a pool sum to 1 or the parts v do (then every flow of the pool is share x delivery);
every row and the objective of the relaxation is a row of the file, coefficient by coefficient."""
import sys,os,json; b=sys.argv[1]; sys.argv=['x',b]
sys.path.insert(0,os.environ.get('NETDIR',os.path.dirname(os.path.abspath(__file__)))); from net import get
import numpy as np, nl
N=get(b); Acol=N.A.tocsr(); ref=None
for ver in ('pq','tp','stp'):
    P=nl.read('pooling_spp'+b+ver); assert P.sense=='min' and all(l>=0 for l in P.lb); prod={}; lin=[]; one=[]
    for k in range(P.m):
        q=nl.full_poly(P,k); two=[t for t in q if len(t)==2]
        if two:
            (t2,),(t1,)=two,[t for t in q if len(t)==1]; assert len(q)==2 and P.cl[k]==P.cu[k]==0 and q[t1]*q[t2]==-1. and abs(q[t1])==1. and t2[0]!=t2[1]; prod.setdefault(t1[0],[]).append(t2)
        else:
            assert all(len(t)==1 for t in q); r={t[0]:c for t,c in q.items()}
            if P.cl[k]==P.cu[k]: assert P.cu[k]==1. and all(c==1. for c in r.values()); one.append(frozenset(r))
            else: assert P.cl[k]==-np.inf; lin.append((r,float(P.cu[k])))
    W=set(prod); fac={v for L in prod.values() for t in L for v in t}; F=[v for v in range(P.n) if v not in fac]; Z=[v for v in F if v not in W]; assert W<=set(F); lin=[(r,u) for r,u in lin if set(r)<=set(F)]; ones=[(r,u) for r,u in lin if u>0]; assert all(c==1. for r,u in ones for c in r.values())
    # pools: pooled flows that share a factor belong together; the capacity row of a pool is the row with exactly its flows
    up={}
    def find(x):
        while up.setdefault(x,x)!=x: up[x]=up[up[x]]; x=up[x]
        return x
    for w,L in prod.items():
        for t in L:
            for v in t: up[find(v)]=find(('w',w))
    comp={}
    for w in W: comp.setdefault(find(('w',w)),set()).add(w)
    sets={frozenset(x) for x in comp.values()}; pr=[j for j,(r,u) in enumerate(ones) if frozenset(r) in sets]; assert len(pr)==len(sets)==len({frozenset(ones[j][0]) for j in pr}),'capacity rows not unique'
    prow=[ones[j] for j in pr]; rest=[x for j,x in enumerate(ones) if j not in set(pr)]; pool={}; src={}; ter={}
    for l,(r,u) in enumerate(prow):
        for v in r: assert v not in pool; pool[v]=l
    assert set(pool)==W
    # supply rows come first; a flow lies in exactly two of the other rows
    seen={}
    for j,(r,u) in enumerate(rest):
        for v in r: seen.setdefault(v,[]).append(j)
    assert set(seen)==set(F) and all(len(x)==2 for x in seen.values()); nS=max(x[0] for x in seen.values())+1; assert min(x[1] for x in seen.values())>=nS; nT=len(rest)-nS
    for v,(i,t) in seen.items(): src[v]=i; ter[v]=t-nS
    nset=len(next(iter(prod.values()))); used=[]
    for s_ in range(nset):
        us={}; ut={}
        for w,L in prod.items():
            for f in L[s_]: us.setdefault(f,set()).add((pool[w],src[w])); ut.setdefault(f,set()).add((pool[w],ter[w]))
        A={}; B={}; ok=True
        for w,L in prod.items():
            u,v=L[s_]; c=[(x,y) for x,y in ((u,v),(v,u)) if len(us[x])==1 and len(ut[y])==1]; ok&=len(c)>=1
            if c: x,y=c[0]; A[x]=(pool[w],src[w]); B[y]=(pool[w],ter[w])
        if not ok or set(A)&set(B) or len(set(A.values()))<len(A) or len(set(B.values()))<len(B): continue
        nl_=len(prow); SA=[frozenset(x for x in A if A[x][0]==l) for l in range(nl_)]; SB=[frozenset(y for y in B if B[y][0]==l) for l in range(nl_)]
        if all(x in one for x in SA): used.append((s_,'source shares sum to 1',len(A),len(B)))
        elif all(x in one for x in SB): used.append((s_,'terminal shares sum to 1',len(A),len(B)))
    assert used,'the flows of a pool are not share x delivery'
    key={w:(src[w],pool[w],ter[w]) for w in W}; key.update({z:(src[z],-1,ter[z]) for z in Z}); assert len(set(key.values()))==len(key)
    su=[u for r,u in rest[:nS]]; tu=[u for r,u in rest[nS:]]; pc=[u for r,u in prow]
    if ref is None:          # pq: the columns of N are variables of this file
        ck=[key[j] for j in N.col]; assert set(N.col)==set(F); d=dict(i=[k[0] for k in ck[:N.nw]],l=[k[1] for k in ck[:N.nw]],t=[k[2] for k in ck[:N.nw]],zi=[k[0] for k in ck[N.nw:]],zt=[k[2] for k in ck[N.nw:]],su=su,tu=tu,pc=pc); assert all(k[1]>=0 for k in ck[:N.nw]) and all(k[1]<0 for k in ck[N.nw:]); ref=ck
        rowsN=[(dict((ck[j],float(c)) for j,c in zip(Acol.indices[Acol.indptr[r]:Acol.indptr[r+1]],Acol.data[Acol.indptr[r]:Acol.indptr[r+1]])),float(N.u[r])) for r in range(Acol.shape[0])]; oN={ck[j]:float(c) for j,c in enumerate(N.c) if c!=0}
    assert set(key.values())==set(ref) and (su,tu,pc)==(d['su'],d['tu'],d['pc']),'networks differ'
    fr={(frozenset((key[v],float(c)) for v,c in r.items() if c!=0),u) for r,u in lin}; miss=[k for k,(r,u) in enumerate(rowsN) if (frozenset((q,c) for q,c in r.items() if c!=0),u) not in fr]; ob=nl.full_poly(P); assert all(len(t)==1 for t in ob); O={key[t[0]]:float(c) for t,c in ob.items() if c!=0}
    dc=max(abs(O.get(k,0.)-oN.get(k,0.)) for k in ref); assert not miss and dc==0.,(len(miss),dc); print('pooling_spp'+b+ver,'| pooled flows',len(W),'direct',len(Z),'sources',nS,'pools',len(prow),'terminals',nT,'|',used[0][1],'(product set %d of %d)'%(used[0][0]+1,nset),'| all %d rows of the relaxation are rows of the file, objective equal'%len(rowsN),flush=True)
json.dump(d,open(os.path.dirname(os.path.abspath(__file__))+'/net_%s.json'%b,'w')); print('OK')
