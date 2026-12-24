"""sfacloc1_K_p: K facilities, 15 customers, L1 distances, fractional assignment x_ik with capacity sum_i cap_i x_ik <= C, demand q_i(z) with covering rows on nested binaries.
For fixed x the best facility coordinates are weighted medians, so some optimum has every facility on the grid {a_i} x {b_i}.  Enumerate facility multisets x minimal demand vectors; prune by Lagrangian bounds (valid for every mu>=0)."""
import sys,subprocess,itertools,json; from nl import *; from ledger import rec; import numpy as np, highspy
def lin(P,k): return not P.con[k] or (P.con[k][0]=='n' and float(P.con[k][1])==0)
def flat(e,s,q):
    if e[0]=='+': [flat(b,s,q) for b in e[1:]]
    elif e[0]=='-': flat(e[1],s,q); flat(e[2],-s,q)
    elif e[0]=='neg': flat(e[1],-s,q)
    else:
        v=[];c=s
        def w(u):
            nonlocal c
            if u[0]=='*':
                if any(b[0]=='+' for b in u[1:]): raise ValueError
                [w(b) for b in u[1:]]
            elif u[0]=='n': c*=float(u[1])
            elif u[0]=='v': v.append(u[1])
            else: raise ValueError(u)
        if e[0]=='*' and any(b[0]=='+' for b in e[1:]):
            i=[t for t,b in enumerate(e[1:],1) if b[0]=='+'][0]; [flat(('*',)+tuple(e[1:i])+(b,)+tuple(e[i+1:]),s,q) for b in e[i][1:]]; return
        w(e); k=tuple(sorted(v)); q[k]=q.get(k,0)+c
def parse(nm):
    P=read(nm); K=int(nm.split('_')[1]); N=15; I=set(P.int); J=[{j:c for j,c in r.items() if c} for r in P.J]; x=lambda i,k:K*i+k; d=lambda i,k:2*K*N//1*0+K*N+K*i+k   # x_ik first, then d_ik
    g={j:c for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}; assert set(g.values())=={1.} and len(g)==N; T=sorted(g)
    eq={}                                       # nonlinear rows: cost_i = q_i sum_k d_ik x_ik
    qv=[None]*N; qc=np.zeros(N); cost=[None]*N
    for r in range(P.m):
        if lin(P,r): continue
        assert P.cl[r]==P.cu[r]==0 and len(J[r])==1; (c_,cc),=J[r].items(); assert cc==1; q={}; flat(P.con[r],1.,q); i=min(min(t) for t in q)//K; assert len(q)==K
        for k in range(K):
            ks=[t for t in q if x(i,k) in t]; assert len(ks)==1; t=ks[0]; o=[j for j in t if j not in (x(i,k),d(i,k))]; assert d(i,k) in t and len(o)<=1
            if o: assert q[t]==-1 and qv[i] in (None,o[0]); qv[i]=o[0]
            else: assert qv[i] is None; qc[i]=-q[t] if k==0 else qc[i]; assert abs(qc[i]+q[t])<1e-12
        cost[i]=c_
    cap=np.zeros(N); C=None; seen=set(); D={}; cov=[]; dem={}; xy=set(); ncap=0
    absr={}                                     # u + X >= a and u - X >= -a  ->  u >= |a-X|
    for r in range(P.m):
        if not lin(P,r): continue
        R=J[r]; lo,up=P.cl[r],P.cu[r]
        if all(j in I for j in R): assert up==np.inf; cov.append((R,lo)); continue
        if any(j in I for j in R): (w,)=[j for j in R if j not in I]; assert R[w]==1 and lo==up and all(c<0 for j,c in R.items() if j!=w); dem[w]=(lo,{j:-c for j,c in R.items() if j!=w}); continue
        if all(j<K*N for j in R):
            if lo==up==1: assert len(R)==K and set(R.values())=={1.} and len({j//K for j in R})==1; seen.add(min(R)//K); continue
            assert lo==-np.inf and len(R)==N; k={j%K for j in R}; assert len(k)==1; v=np.array([R[x(i,min(k))] for i in range(N)]); assert ncap==0 or ((v==cap).all() and up==C); cap=v; C=up; ncap+=1; continue
        if any(K*N<=j<2*K*N for j in R): (w,)=[j for j in R if K*N<=j<2*K*N]; o=[j for j in R if j!=w]; assert R[w]==1 and lo==up==0 and len(o)==2 and all(R[j]==-1 for j in o); D[w]=o; continue
        if len(R)==2 and up==np.inf: absr.setdefault(None,[]).append((R,lo)); continue
        assert len(R)==2 and lo==-np.inf and up==0 and set(R.values())=={-1.,1.},(r,R,lo,up); a=[j for j in R if R[j]==1][0]; b=[j for j in R if R[j]==-1][0]; assert b in g and cost.count(a)==1 and T.index(b)==cost.index(a)
        xy.add(b)
    assert len(seen)==N and ncap==K and len(D)==K*N and len(xy)==N
    sym=[]; ge={}                                       # (u, X) -> list of (sign of X, rhs)
    for R,lo in absr[None]:
        p=[j for j in R if any(j in o for o in D.values())]
        if not p: sym.append((R,lo)); assert lo==0 and sorted(R.values())==[-1.,1.]; continue           # order of two facility coordinates: symmetry breaking only
        assert len(p)==1 and R[p[0]]==1,(R,lo,p,D); X=[j for j in R if j!=p[0]][0]; ge.setdefault((p[0],X),[]).append((R[X],lo))
    au={}
    for (u,X),L in ge.items():
        L=dict(L)
        if 1. not in L: L[1.]=-L[-1.]; assert P.lb[X]==L[1.],(u,X,L)          # |a-X|=X-a because X>=a
        if -1. not in L: L[-1.]=-L[1.]; assert P.ub[X]==L[1.],(u,X,L)
        assert set(L)=={1.,-1.} and L[1.]==-L[-1.]; assert u not in au; au[u]=(X,L[1.])
    A=np.zeros(N);B=np.zeros(N); XY={}
    for i in range(N):
        for k in range(K):
            (X1,a1),(X2,a2)=sorted(au[u] for u in D[d(i,k)]); assert XY.setdefault(k,(X1,X2))==(X1,X2)
            if k==0: A[i],B[i]=a1,a2
            else: assert (A[i],B[i])==(a1,a2)
    for k in range(K): assert P.lb[XY[k][0]]<=A.min() and P.ub[XY[k][0]]>=A.max() and P.lb[XY[k][1]]<=B.min() and P.ub[XY[k][1]]>=B.max()
    loc={j for v in XY.values() for j in v}; assert all(set(R)<=loc for R,_ in sym) and (not sym or len({[t for t in (0,1) if j in [XY[k][t] for k in range(K)]][0] for R,_ in sym for j in R})==1)
    base=qc.copy(); opt=[{} for _ in range(N)]
    for i in range(N):
        if qv[i] is not None: base[i],opt[i]=dem[qv[i]]
    return P,K,A,B,cap,C,base,opt,cov,qv,cost,T,XY,au,D,d,x
def minimal(base,opt,cov):
    """all inclusion-minimal feasible 0/1 vectors of the monotone rows (cover rows, plus z_b>=z_a implications) -> demand vectors, Pareto filtered"""
    imp={}; rows=[]
    for R,lo in cov:
        if lo==0: (a,),(b,)=[j for j in R if R[j]==-1],[j for j in R if R[j]==1]; imp.setdefault(a,set()).add(b)
        else: assert lo==1 and set(R.values())=={1.}; rows.append(frozenset(R))
    allz=sorted({j for o in opt for j in o}|{j for r in rows for j in r}|set(imp))
    def close(j):
        S={j};st=[j]
        while st:
            for b in imp.get(st.pop(),()): 
                if b not in S: S.add(b); st.append(b)
        return frozenset(S)
    cl={j:close(j) for j in allz}; bit={j:1<<t for t,j in enumerate(allz)}; m=lambda S:sum(bit[j] for j in S); cm={j:m(cl[j]) for j in allz}; rm=[m(r) for r in rows]; inc={c:i for i,o in enumerate(opt) for c in o}
    up={j:m([a for a in allz if j in cl[a]]) for j in allz}            # forbidding j forbids everything that implies j
    out={}; sys.setrecursionlimit(10000); cnt=0
    def go(on,off,idx):
        nonlocal cnt; cnt+=1
        best=None
        for t in idx:
            if rm[t]&on: continue
            f=rm[t]&~off
            if not f: return
            c=bin(f).count('1')
            if best is None or c<best[0]:
                best=(c,t,f)
                if c==1: break
        if best is None: q=tuple(round(sum(v for j,v in o.items() if on&bit[j]),9) for o in opt); out.setdefault(q,on); return
        idx=[t for t in idx if not rm[t]&on]; f=best[2]; o2=off
        for j in allz:
            if f&bit[j]:
                if not cm[j]&o2: go(on|cm[j],o2,idx)
                o2|=up[j]
    go(0,0,list(range(len(rm)))); Q=np.array(sorted(out)); keep=np.ones(len(Q),bool)
    for a in range(len(Q)):
        if keep[a]: dom=(Q>=Q[a]-1e-9).all(1); dom[a]=False; keep&=~dom
    return Q[keep],[[j for j in allz if out[tuple(q)]&bit[j]] for q in Q[keep]],cnt,rows,imp
if __name__=='__main__':
    for nm in sys.argv[1:]:
        P,K,A,B,cap,C,base,opt,cov,qv,cost,T,XY,au,D,d,x=parse(nm); Q,Z,cnt,rows,imp=minimal(base,opt,cov); q=base+Q; ub=min(objective(P,solx(P,v)) for v in readsol(nm).values())
        print(nm,'K',K,'cap total',cap.sum(),'K*C',K*C,'minimal demand vectors',len(q),'search nodes',cnt,'listed',ub,flush=True)
        open('runs/%s.sf'%nm,'w').write('%d %d %.17g %.17g\n'%(K,len(q),C,ub)+'\n'.join(' '.join('%.17g'%t for t in v) for v in (A,B,cap,*q))); json.dump(dict(Z=[list(map(int,z)) for z in Z]),open('runs/%s.z.json'%nm,'w'))
