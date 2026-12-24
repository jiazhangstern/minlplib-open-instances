"""Common representation of the pooling_spp* triples: path flows w[k] = source i -> pool l -> terminal j, direct flows z, linear rows shared by pq / tp / stp."""
import re,json,os,sys; from show import *; from ledger import rec; from common import table; import numpy as np; from scipy import sparse
nz=lambda r:{j:c for j,c in r.items() if c}
def load(nm):
    P=read(nm); fac={}; lin=[]; one=[]
    for k in range(P.m):
        if P.con[k][0]!='n':
            a=re.fullmatch(r'neg\(\(x(\d+)\*x(\d+)\)\)',s(P.con[k])); (w,c),=nz(P.J[k]).items(); assert a and c==1 and P.cl[k]==P.cu[k]==0; fac.setdefault(w,[]).append((int(a.group(1)),int(a.group(2))))
        else: lin.append((nz(P.J[k]),P.cl[k],P.cu[k]))
    g=np.zeros(P.n)
    for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)): g[j]=c
    used={v for f in fac.values() for q in f for v in q}; W=sorted(fac); Z=[j for j in range(P.n) if j not in used and j not in fac]; return P,g,fac,lin,W,Z
def sigs(P,g,lin,cols):            # column signature over the inequality rows that involve only w and z
    S=set(cols); rows=[(r,l,u) for r,l,u in lin if set(r)<=S and l<-1e300]; d={j:[('o',round(g[j],9))] for j in cols}
    for k,(r,l,u) in enumerate(rows):
        for j,c in r.items(): d[j].append((k,round(c,9)))
    return {j:tuple(d[j]) for j in cols},[round(u,9) for r,l,u in rows]
def triple(base):
    M={v:load(base+v) for v in('pq','tp','stp')}; sg={}
    for v,(P,g,fac,lin,W,Z) in M.items(): sg[v]=sigs(P,g,lin,W+Z)
    ref=sg['pq']; assert all(sg[v][1]==ref[1] for v in sg),'right-hand sides differ'; inv={}
    for v in sg:
        q={}
        for j,t in sg[v][0].items(): q.setdefault(t,[]).append(j)
        inv[v]=q
    assert all(set(inv[v])==set(inv['pq']) for v in inv),'column signatures differ'; dup=sum(len(a)>1 for a in inv['pq'].values()); assert dup==0,('duplicate columns',dup)
    mp={v:{inv['pq'][t][0]:inv[v][t][0] for t in inv['pq']} for v in inv}; return M,mp          # pq column -> column of variant v
def topology(M,mp):                # consistent (source-pool arc, pool-terminal arc) labels across the variants
    P,g,fac,lin,W,Z=M['pq']; arcs={w:fac[w][0] for w in W}; Q={a for a,b in arcs.values()}; ones=[r for r,l,u in lin if l==u==1]; assert all(set(r.values())=={1.} for r in ones); qp={}
    for l,r in enumerate(ones):
        for j in r: qp[j]=l
    if set(qp)!=Q: arcs={w:(b,a) for w,(a,b) in arcs.items()}; Q={a for a,b in arcs.values()}
    assert set(qp)==Q; return arcs,qp,len(ones)
def lift(M,mp,arcs,v,f):           # f: dict pq-column -> flow (paths and direct).  Build the full point of variant v
    P,g,fac,lin,W,Z=M[v]; x=np.zeros(P.n); qi={}; yo={}; pool={}
    for k,val in f.items(): x[mp[v][k]]=val
    P0,_,_,lin0,W0,_=M['pq']
    for w in W0: i,j=arcs[w]; qi[i]=qi.get(i,0)+f[w]; yo[j]=yo.get(j,0)+f[w]; pool.setdefault(i,set()).add(j)
    return x,qi,yo
