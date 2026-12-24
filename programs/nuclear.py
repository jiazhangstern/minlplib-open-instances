"""nuclear*: max k_T.  Rows: k_t R_it = sum_j G_ij p_jt with p=K R;  sum w_i p_it = 1;  p_it<=f;  K_i,t+1 = K_it - a p_it;  K_i1 = 1.2 fresh_i + (reloaded end-of-cycle K).
Claim: k_T <= 1.2 * max_j (G^T y)_j/y_j for every y>0.  Proof: at the last step k p_i = K_i (G p)_i; if K_i<=1.2 wherever it matters, sum y_i(...)/K_i over K_i>0.
K<=1.2: (A) trajectory formulations: age index makes reloading acyclic -> induction.  (B) assignment formulations x_ij: each j is reused at most once, so a node is either on a chain starting fresh
(K<=1.2) or on a cycle; on a cycle K is nonincreasing and returns, so p=0 there for t<T.  Let A=supp p_{T-1}; nodes adjacent to A outside A have R>0,p=0 => K=0, stays 0; the remaining set C is not
adjacent to A.  w(A)>=1/f, so if C is nonempty w(C)<=W-1/f-min w < 1/f (checked) and power at T cannot live in C alone; on A all K<=1.2 and the equation restricts to A."""
import sys; from nl import *; from ledger import rec; from fractions import Fraction as Fr; import networkx as nx
def terms(e):
    out=[]
    def go(e,m):
        o=e[0]
        if o=='+': [go(a,m) for a in e[1:]]
        elif o=='-': go(e[1],m); go(e[2],-m)
        elif o=='neg': go(e[1],-m)
        elif o=='n': out.append((m*Fr(e[1]),()))
        else:
            c=Fr(1);v=[]
            def f(e):
                nonlocal c
                if e[0]=='*': f(e[1]);f(e[2])
                elif e[0]=='n': c*=Fr(e[1])
                elif e[0]=='v': v.append(e[1])
                elif e[0]=='neg': c=-c;f(e[1])
                else: raise ValueError(e[0])
            f(e); out.append((m*c,tuple(sorted(v))))
    go(e,1); return out
def parse(nm):
    P=read(nm); kT=[j for j,c in P.g.items() if c]; assert P.sense=='min' and len(kT)==1 and P.g[kT[0]]==-1; kT=kT[0]; Q={}; nrm=[];bal=[];burn=[];cap=[];rest=[]
    for k in range(P.m):
        nz={j:c for j,c in P.J[k].items() if c}
        if P.con[k] in (None,('n','0')): rest.append((k,[],nz)); continue
        t=terms(P.con[k])
        if not nz and P.cl[k]==P.cu[k]==1: nrm.append((k,t))
        elif not nz and P.cl[k]==P.cu[k]==0 and sum(c<0 for c,_ in t)==1 and min(t)[0]==-1: bal.append((k,t))
        elif not nz and len(t)==1 and not np.isfinite(P.cl[k]): cap.append((k,t,Fr(P.cu[k])))
        elif len(nz)<=1 and len(t)==2 and {len(v) for _,v in t}=={1,2} and P.cl[k]==P.cu[k]==0: burn.append((k,t,nz))
        else: rest.append((k,t,nz))
    return P,kT,nrm,bal,burn,cap,rest
def analyse(nm,log=True):
    P,kT,nrm,bal,burn,cap,rest=parse(nm); prod=[set(v for _,v in t) for _,t in nrm]; allp=set().union(*prod)
    # split product pairs into (K,R): keff vars are in no product pair of nrm; R_i is the partner of keff in the balance rows
    R={}; kk=set()
    for k,t in bal:
        v=[v for c,v in t if c==-1][0]; Rk=[a for a in v if any(a in p for p in allp)]; ke=[a for a in v if a not in Rk]; assert len(Rk)==1 and len(ke)==1; R[Rk[0]]=(ke[0],k,t); kk.add(ke[0])
    pr={}                                       # R var -> (K var, product)
    for p in allp: a,b=p; r,K=(a,b) if a in R else (b,a); assert r in R and K not in R; pr[r]=K
    steps=[[r for r in R if R[r][0]==ke] for ke in sorted(kk)]; T=len(steps); assert kT in kk
    last=[r for r in R if R[r][0]==kT]; w={}
    for k,t in nrm:
        if all(set(v)&set(last) for _,v in t):
            for c,v in t: r=[a for a in v if a in R][0]; w[r]=c
    assert set(w)==set(last); ix={r:i for i,r in enumerate(last)}; n=len(last); G=[[Fr(0)]*n for _ in range(n)]
    for r in last:
        for c,v in R[r][2]:
            if c==-1 and kT in v: continue
            rj=[a for a in v if a in R]; assert len(rj)==1 and pr[rj[0]] in v and c>0; G[ix[r]][ix[rj[0]]]+=c
    f={c for _,_,c in cap}; assert len(f)==1 and len(cap)==len(R); f=f.pop(); W=sum(w.values()); assert all(P.lb[r]>=0 and P.lb[pr[r]]>=0 for r in R)
    alpha={-c/c1 for _,t,nz in burn for c,v in t if len(v)==2 for c1 in [1]}
    init=[(k,t,nz) for k,t,nz in rest if any(abs(c+1.2)<1e-12 for c in nz.values())]
    S=nx.Graph(); S.add_nodes_from(range(n)); S.add_edges_from((i,j) for i in range(n) for j in range(n) if i!=j and G[i][j]); con=nx.is_connected(S)
    g=np.array([[float(v) for v in r] for r in G]); y=np.ones(n)
    for _ in range(5000): z=g.T@y; y=z/z.max()
    y=[Fr(float(v)).limit_denominator(10**6) for v in y]; rho=max(sum(G[i][j]*y[i] for i in range(n))/y[j] for j in range(n)); bd=Fr(12,10)*rho; ok=W-1/f-min(w.values())<1/f
    if log: print('%-10s nodes %d steps %d weight %s cap %s ->1/f %.4g | initial-K rows %d/%d burn rows %d/%d | connected %s, support condition %s | rho %.6f bound k<=%.6f'%(nm,n,T,W,float(f),float(1/f),len(init),n,len(burn),n*(T-1),con,ok,float(rho),float(bd)))
    return dict(P=P,last=last,R=R,pr=pr,w=w,G=g,f=float(f),W=W,init=init,rest=rest,steps=steps,rho=rho,bd=bd,ok=ok and con and len(init)==n,ix=ix,kk=sorted(kk),burn=burn,kT=kT)
def fresh_and_type(A,nm):
    """largest fresh K, and a structural check of the reloading rows: 'assign' (K1_i = Kf*fresh_i + sum_j x_ij K_jT, each j used at most once) or 'traj' (dependence between end-of-cycle values is acyclic)"""
    P=A['P']; K1=[A['pr'][r] for r in sorted(A['last'],key=lambda r:0)]; Kall=set(A['pr'].values()); KT={A['pr'][r] for r in A['last']}
    first=set(Kall)-{j for _,t,nz in A['burn'] for j in nz}      # K vars that are not produced by a burn row
    eq=[(k,t,nz) for k,t,nz in A['rest'] if len(set(nz)&first)==1 and P.cl[k]==P.cu[k]==0]; assert len(eq)==len(first)==len(A['last']); Kf=0; I=set(P.int); alias={}
    for k,t,nz in A['rest']:
        if not t and len(nz)==2 and P.cl[k]==P.cu[k]==0 and set(nz.values())=={1.,-1.}: a,b=sorted(nz); alias[a]=b if a not in I and b in I else a; alias[b]=a if b not in I and a in I else b
    al=lambda v:alias.get(v,v) if v not in I else v
    dep={}; aux=set(); kinds=set()
    for k,t,nz in eq:
        kv=(set(nz)&first).pop(); assert nz[kv]==1
        for j,c in nz.items():
            if j==kv: continue
            assert c<0; 
            if c==-1 and j not in I: kinds.add('lin')      # linearised product z_ij<=K_jT, z_ij<=Kmax x_ij, or Kf*fresh written through z
            else: Kf=max(Kf,-c)
        for c,v in t:
            assert c==-1; q=[a for a in v if a in KT]; u=[a for a in v if a not in KT]
            if q: kinds.add('assign')
            else: kinds.add('traj'); dep.setdefault(kv,[]).append(v)
    if kinds=={'traj'}:
        tau={}
        for k,t,nz in A['rest']:
            if t and len(nz)==1 and list(nz.values())==[1.] and P.cl[k]==P.cu[k]==0 and all(set(v)&KT for _,v in t): tau[list(nz)[0]]={al([a for a in v if a not in KT][0]) for _,v in t}
        # sum of weights in each tau row must be 1 (convex combination): find the normalisation row over the same x-set
        ok=True; rows=[{al(j):c for j,c in nz.items()} for k,t,nz in A['rest'] if not t and P.cl[k]==P.cu[k]==1]
        for k,t,nz in A['rest']:
            if t and len(nz)==1 and list(nz)[0] in tau: W={al([a for a in v if a not in KT][0]):-float(c) for c,v in t}; ok&=any(r==W for r in rows)
        D=nx.DiGraph()
        for kv,vs in dep.items():
            for v in vs:
                th=[a for a in v if a in tau]; assert len(th)==1; x=al([a for a in v if a not in tau][0]); [D.add_edge(o,th[0]) for o,X in tau.items() if x in X]
        return Kf,'traj',ok and nx.is_directed_acyclic_graph(D)
    if kinds=={'lin'}:                                      # z_ij<=Kc*x_ij and sum_j x_ij+fresh_i<=1  => K1_i<=Kc
        up={}; frs={}
        for k,t,nz in A['rest']:
            if not t and len(nz)==2 and P.cu[k]==0 and not np.isfinite(P.cl[k]):
                x=[j for j in nz if j in I]; z=[j for j in nz if j not in I]
                if len(x)==1 and len(z)==1 and nz[z[0]]==1: up[z[0]]=(x[0],-nz[x[0]])
        ones=[set(nz) for k,t,nz in A['rest'] if not t and P.cu[k]==1 and P.cl[k]==1 and set(nz.values())=={1.}]; ok=True; Kc=0
        for k,t,nz in eq:
            X=set()
            for j,c in nz.items():
                if j in first: continue
                if j in I: X.add(j); Kc=max(Kc,-c)
                else: ok&=j in up; X.add(up[j][0]); Kc=max(Kc,up[j][1]*-c)
            ok&=any(X<=o for o in ones)
        return Kc,'linearised',ok
    if kinds=={'assign'}:
        ok=True; ones=[(set(nz),P.cl[k]) for k,t,nz in A['rest'] if not t and P.cu[k]==1 and set(nz.values())=={1.}]; bycol={}
        for k,t,nz in eq:
            X=set()
            for j,c in nz.items():
                if j not in first: X.add(j)
            for c,v in t: q=[a for a in v if a in KT][0]; x=[a for a in v if a not in KT][0]; X.add(x); bycol.setdefault(q,set()).add(x)
            ok&=any(X<=o for o,_ in ones)
        ok&=all(any(X<=o for o,_ in ones) for X in bycol.values()); return Kf,'assign',ok
    return None,str(kinds),False
if __name__=='__main__':
    for nm in sys.argv[1:]:
        A=analyse(nm,False); Kf,ty,ok=fresh_and_type(A,nm); base=nx.is_connected(nx.Graph([(i,j) for i in range(len(A['last'])) for j in range(len(A['last'])) if A['G'][i][j]>0])); good=ok and base and (ty!='assign' or A['ok'] or A['W']-1/Fr(A['f']).limit_denominator(10**6)-min(A['w'].values())<1/Fr(A['f']).limit_denominator(10**6))
        b=float(Fr(Kf).limit_denominator(1000)*A['rho'])*(1+1e-15); print('%-10s fresh K %.3g type %s structure ok %s rho %.6f => k <= %.6f'%(nm,Kf,ty,good,float(A['rho']),b),end=' | ',flush=True)
        if good: r=rec(nm,-b,'rigorous','neutron balance: k_T <= K_fresh * max_j (G^T y)_j/y_j with y the (rounded) Perron vector, exact rational evaluation; reload structure checked (%s)'%ty); print(r['listed_dual'],r['new_dual'],r['listed_primal'],r['improved_dual'])
        else: print('not recorded')
