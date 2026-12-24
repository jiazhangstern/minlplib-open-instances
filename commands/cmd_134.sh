# recorded: orth_d3m6_pl, orth_d4m6_pl
cd . && grep -E "DONE|TIME" runs/mcbb_*.log | cut -c1-160; .venv/bin/python - <<'EOF' 2>&1 | cut -c1-260
import re,glob; from nl import *; from ledger import rec; import numpy as np, itertools, math
for f in glob.glob('runs/mcbb_*.log'):
    t=open(f).read(); m=re.search(r'(sporttournament\d+) DONE bound (\S+) incumbent (\S+) nodes (\d+)',t)
    if m:
        nm=m[1]; P=read(nm); X=max([solx(P,d) for d in readsol(nm).values()],key=lambda x:objective(P,x)); X=np.array(X); z=[v for v in range(P.n) if v not in P.int][0]; X[P.int]=np.round(X[P.int]); X[z]=float(m[3]); assert violation(P,X)<1e-9 and float(m[2])==float(m[3])
        r=rec(nm,float(m[2]),'numeric','branch and cut with odd-cycle cuts, %s nodes, node bounds recomputed from LP multipliers, attainable values are even'%m[4],x=list(X)); print(nm,{k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
# orth: sum_i y_i*row_i = d*sum_T p_T^2 y_T ; |p_T|<=x41 ; sum y = d ; Maclaurin e_d(y)<=C(m,d)(d/m)^d
for nm,d in (('orth_d3m6_pl',3),('orth_d4m6_pl',4)):
    P=read(nm); rng=np.random.default_rng(0); (ob,)=[j for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c]; S=[k for k in range(P.m) if P.cl[k]==P.cu[k]==d and not (P.con[k] and P.con[k][0]!='n')]; assert len(S)==1; Y=sorted(j for j,c in P.J[S[0]].items() if c); assert len(Y)==6 and all(P.J[S[0]][j]==1 and P.lb[j]>=0 for j in Y)
    one=[k for k in range(P.m) if P.cl[k]==P.cu[k]==1]; assert len(one)==6
    prod=[(k,[j for j,c in P.J[k].items() if c][0]) for k in range(P.m) if P.cl[k]==P.cu[k]==0 and len([c for c in P.J[k].values() if c])==1 and list(c for c in P.J[k].values() if c)==[1.]]; aux=[j for _,j in prod]
    pl=[j for j in range(P.n) if j not in Y and j not in aux and j!=ob]; assert len(pl)==math.comb(6,d)
    for p in pl:                                    # x41>=|p|
        assert sum(1 for k in range(P.m) if {j:c for j,c in P.J[k].items() if c} in ({p:1.,ob:-1.},{p:-1.,ob:-1.}) and P.cu[k]==0)==2,p
    e=lambda y:sum(math.prod(c) for c in itertools.combinations(y,d))
    for t in range(200):
        x=np.zeros(P.n); y=rng.random(6); y*=d/y.sum(); x[Y]=y; x[pl]=rng.normal(size=len(pl))
        for _ in range(4):
            for k,j in prod: x[j]-=activity(P,k,x)
        a=[activity(P,k,x) for k in one]; x1=x.copy(); x1[pl]=1; b=[activity(P,k,x1) for k in one]; x2=x.copy(); x2[pl]=0; assert max(abs(activity(P,k,x2)) for k in one)<1e-12
        # which y goes with which row: match row k -> y index by missing dependence
        if t==0:
            mt=[]
            for k in one:
                miss=[]
                for i,j in enumerate(Y):
                    z=x1.copy(); z[j]*=1.7
                    for _ in range(4):
                        for kk,jj in prod: z[jj]-=activity(P,kk,z)
                    if abs(activity(P,k,z)-activity(P,k,x1))<1e-12: miss.append(i)
                assert len(miss)==1; mt.append(miss[0])
            assert sorted(mt)==list(range(6))
        assert abs(sum(y[mt[r]]*b[r] for r in range(6))-d*e(y))<1e-10 and all(ai<=(x[pl]**2).max()*bi+1e-12 for ai,bi in zip(a,b)) and e(y)<=math.comb(6,d)*(d/6)**d+1e-12
    lb=1/math.sqrt(math.comb(6,d)*(d/6)**d); r=rec(nm,lb*(1-1e-15),'theorem','weighted sum of the 6 normalisation rows gives sum_T p_T^2 y_T = 1; |p_T|<=x and Maclaurin inequality e_%d(y)<=C(6,%d)(%d/6)^%d'%(d,d,d,d)); print(nm,{k:r[k] for k in('listed_dual','new_dual','listed_primal','relgap','closed')})
EOF
