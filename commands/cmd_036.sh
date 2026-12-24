# recorded: eg_all_s
cd . && .venv/bin/python - <<'EOF'
s=open('egx.py').read()
s=s.replace("assert all(f[1]==t for c,f in T if f and f[0]=='lin'); T=[q for q","L0=[(f[1],c) for c,f in T if f and f[0]=='lin']; T=[q for q")
s=s.replace("lin={ix[j]:c for j,c in P.J[k].items() if j!=t and c}; assert not lin","lin=np.zeros(len(X))\n        for j,c in [*P.J[k].items(),*L0]:\n            if j!=t: lin[ix[j]]+=c")
s=s.replace("K.append((b,c0,C,A,Q,P.cl[k],P.cu[k]))","K.append((b,c0,C,A,Q,P.cl[k],P.cu[k],lin))")
s=s.replace("for k,(b,c0,C,A,Q,l,u) in enumerate(K): v=c0+","for k,(b,c0,C,A,Q,l,u,lin) in enumerate(K): v=c0+lin@y+")
s=s.replace("print('  terms'","print('  lin',[int((k[7]!=0).sum()) for k in K]); print('  terms'")
open('egx.py','w').write(s)
EOF
.venv/bin/python egx.py eg_all_s eg_int_s eg_disc_s eg_disc2_s 2>&1 | cut -c1-420 | tail -24
cat > eg_enum.py <<'EOF'
"""eg_all_s: every x is integer, so enumerate all points; min t = max over rows. exact up to double rounding (~1e-12)"""
from egx import *; from ledger import rec; import itertools
P,X,t,K,I=extract('eg_all_s'); assert all(I); G=np.array(list(itertools.product(*[range(int(P.lb[j]),int(P.ub[j])+1) for j in X])),float)
lo=np.full(len(G),max(P.lb[t],-1e300)); ok=np.ones(len(G),bool); hi=np.full(len(G),min(P.ub[t],1e300))
for b,c0,C,A,Q,l,u,lin in K:
    v=c0+G@lin
    for c,a,q in zip(C,A,Q): v+=c*np.exp(-((G-q)**2)@a)
    if b==0: ok&=(v>=l-1e-9)&(v<=u+1e-9)
    elif b>0: lo=np.maximum(lo,(l-v)/b); hi=np.minimum(hi,(u-v)/b)
    else: lo=np.maximum(lo,(u-v)/b); hi=np.minimum(hi,(l-v)/b)
ok&=lo<=hi+1e-9; i=np.where(ok)[0][np.argsort(lo[ok])]; print('points',len(G),'feasible',ok.sum(),'best',lo[i[:3]],G[i[:2]])
x=np.zeros(P.n); x[X]=G[i[0]]; x[t]=lo[i[0]]; r=rec('eg_all_s',lo[i[0]]-1e-9,'exact','all %d integer points enumerated'%len(G),x=list(x)); print({k:r[k] for k in ('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
.venv/bin/python eg_enum.py
