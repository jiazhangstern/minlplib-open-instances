"""completeness of the pattern list: random objectives over the ORIGINAL binary rows (MILP), extract the schedule, look it up (modulo rotation)"""
from mplrun import *
for nm in ('multiplants_stg1','multiplants_stg1a','multiplants_stg1b'):
    I=Inst(nm); P,C,rate,tr,F,T_,amt,Jd,lin=data(nm); K,U=I.K,I.U; y0=C['y0']; nid={'multiplants_stg1':217,'multiplants_stg1a':208,'multiplants_stg1b':233}[nm]; PT=patterns(I); S=set(PT); g=np.random.default_rng(5); B=[j for j in range(y0,P.n) if P.ub[j]<=1]; pos={j:i for i,j in enumerate(B)}; rows=[k for k in lin if all(j in pos for j in Jd(k))]; trn={j:(tr[j][0],F[j][0]%3,T_[j][0]%3,tr[j][1]) for j in tr}; first=min(rows,key=lambda k:-k); seen=set(); miss=[]; n=0; skip=0; t=time.time()
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.addVars(len(B),np.zeros(len(B)),np.ones(len(B))); h.changeColsIntegrality(len(B),np.arange(len(B),dtype=np.int32),np.array([highspy.HighsVarType.kInteger]*len(B)))
    for k in rows: J=Jd(k); h.addRow(P.cl[k],P.cu[k],len(J),np.array([pos[j] for j in J],dtype=np.int32),np.array(list(J.values()),float))
    while time.time()-t<22:
        c=g.normal(size=len(B)); c[[pos[j] for j in tr]]-=g.choice([0,1,3]); h.changeColsCost(len(B),np.arange(len(B),dtype=np.int32),c); h.run(); x=np.round(np.array(h.getSolution().col_value)); n+=1; pat=[[None]*K for _ in range(U)]
        for j in B:
            if x[pos[j]]>.5:
                if j in tr: u,a,b,k=trn[j]; pat[u][k]=(a,b)
                else: q=j-(nid if j>=nid else y0); 
                if j not in tr:
                    if j>=nid: s,r=divmod(q,U*K); u,k=divmod(r,K)
                    else: u,r=divmod(q,3*K); s,k=divmod(r,K)
                    assert pat[u][k] is None; pat[u][k]=s
        pat=tuple(tuple(p) for p in pat); assert all(a is not None for p in pat for a in p)
        cov=lambda us:{a for u in us for a in pat[u] if not isinstance(a,tuple)}
        if len(cov(I.S1))<3 or len(cov(I.S2))<3: skip+=1; continue
        seen.add(pat); 
        if not any(tuple(rot(p,r) for p in pat) in S for r in range(K)): miss.append(pat)
    print(nm,'binary rows',len(rows),'random schedules',n,'distinct with all products',len(seen),'without some product (infeasible)',skip,'missing from the list',len(miss),miss[:1])
