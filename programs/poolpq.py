"""pooling model written with blended qualities C_pk (p form) -> proportion form.
pool p: outflows y_j (all multiplied by the same quality variables), inflows x_i with quality C_ik, one inflow possibly eliminated (balance row one-sided).
q_ip = share of inflow i, z_ipj = q_ip*y_j ;  C_pk*y_j = sum_i C_ik z_ipj  (exact)."""
import numpy as np, collections
TOT0=1e-9
def pq(P,lb,ub,rows,ob,X):
    INF=np.inf; pr={m for r,_,_ in rows for m in r if len(m)==2}; nb=collections.defaultdict(set)
    for i,j in pr: nb[i].add(j); nb[j].add(i)
    qual=set()                                                     # quality variables: those that occur in products and in no linear term
    lin={m[0] for r,_,_ in rows for m in r if len(m)==1}|{m[0] for m in ob}
    qual={v for v in nb if v not in lin}; assert all((i in qual)!=(j in qual) for i,j in pr),'not a pooling model'
    pools=collections.defaultdict(list)
    for v in qual: pools[frozenset(nb[v])].append(v)
    lb,ub=list(lb),list(ub); X=list(X); names=[P.vn[j] for j in range(P.n)]; new=[]; sub={}; used=set(); skip=0; lost=0; lost=0
    def var(l,u,x,n): lb.append(l);ub.append(u);X.append(x);names.append(n); return len(lb)-1
    for O,Q in sorted(pools.items(),key=lambda t:min(t[1])):
        O=sorted(O); qr={}
        for t,(r,a,b) in enumerate(rows):                          # quality balance: equality, products of exactly one quality with all outflows
            ps=[m for m in r if len(m)==2]; vs={(m[0] if m[0] in qual else m[1]) for m in ps}
            if a==b==0 and len(vs)==1 and next(iter(vs)) in Q and len(ps)==len(O): qr[next(iter(vs))]=t
        assert set(qr)==set(Q),'quality balance missing'; I=set()
        for t in qr.values(): I|={m[0] for m in rows[t][0] if len(m)==1 and m[0] not in O}
        bal=[(t,r,a,b) for t,(r,a,b) in enumerate(rows) if set(m[0] for m in r)>=set(O) and all(len(m)==1 for m in r) and len({r[(j,)] for j in O})==1 and a==0 and any(r[m]*r[(O[0],)]<0 for m in r)]
        if not bal: skip+=1; continue                              # no flow balance in the model: this pool keeps its quality products
        t,r,a,b=min(bal,key=lambda q:len(q[1])); g=r[(O[0],)]; I2=sorted(m[0] for m in r if m[0] not in O); assert I<=set(I2) and all(abs(r[(i,)]+g)<1e-12 for i in I2),'odd balance'
        cap=INF                                                     # sum of outflows <= cap
        for r2,a2,b2 in rows:
            if all(len(m)==1 for m in r2) and np.isfinite(b2) and len(r2)>=len(O) and all(abs(r2.get((j,),0)-r2.get((O[0],),0))<1e-12 and r2.get((j,),0)>0 for j in O) and all(c>=0 or m[0] in I2 for m,c in r2.items()):
                if all(c>=0 for c in r2.values()) and all(lb[m[0]]>=0 for m in r2): cap=min(cap,b2/r2[(O[0],)])
        cap=min(cap,sum(ub[j] for j in O)); In=list(I2); two=(a==b)
        tot=sum(X[j] for j in O)
        if not two:
            e=var(0.,cap,max(tot-sum(X[i] for i in I2),0.),'in0_%s'%P.vn[Q[0]]); new.append(({**{(j,):1. for j in O},**{(i,):-1. for i in I2},(e,):-1.},0.,0.)); In.append(e)
        C={}
        for k,t in qr.items():
            r=rows[t][0]; sc=[c for m,c in r.items() if len(m)==2]; assert max(sc)-min(sc)<1e-12; sc=sc[0]; sh={round(r.get((j,),0.)/sc,9) for j in O}; assert len(sh)==1,'uneven shift'; sh=r.get((O[0],),0.)/sc
            for i in I2: C[i,k]=-(sh+r.get((i,),0.)/sc)
            if not two: C[In[-1],k]=-sh
            else: assert abs(sh)<1e-12
            used.add(t)
        qv={i:var(0.,1.,(X[i]/tot if tot>TOT0 else (1. if i==In[0] else 0.)),'q_%s_%s'%(names[i],P.vn[Q[0]])) for i in In}
        new.append(({(qv[i],):1. for i in In},1.,1.))
        key=lambda i,j: tuple(sorted((qv[i],j)))
        for j in O: new.append(({**{key(i,j):1. for i in In},(j,):-1.},0.,0.))
        for i in In:
            new.append(({**{key(i,j):1. for j in O},(i,):-1.},0.,0.))
            if np.isfinite(cap): new.append(({(i,):1.,(qv[i],):-cap},-INF,0.))
        for k in Q:
            for j in O: sub[tuple(sorted((k,j)))]={key(i,j):C[i,k] for i in In}
            # range of the blended quality given in the model, multiplied by nothing: only where it is tighter than the inflow hull
            cs=[C[i,k] for i in In]; lost+=lb[k]>min(cs)+1e-6 or ub[k]<max(cs)-1e-6
            X[k]=min(max(X[k],lb[k]),ub[k])
    out=[]
    for t,(r,a,b) in enumerate(rows):
        if t in used: continue
        q=collections.defaultdict(float)
        for m,c in r.items():
            if m in sub:
                for m2,c2 in sub[m].items(): q[m2]+=c*c2
            else: q[m]+=c
        out.append(({m:c for m,c in q.items() if abs(c)>1e-13},a,b))
    print('pools',len(pools),'kept in quality form',skip,'qualities',len(qual),'proportions',sum(1 for n in names if n.startswith('q_')),'quality ranges narrower than the inflow hull (dropped, still a relaxation)',lost,'path flows',len({m for v in sub.values() for m in v}))
    return np.array(lb,float),np.array(ub,float),out+new,ob,np.array(X,float),len(lb),names
