# recorded: ex8_6_2
cd . && cat > morse5chk.py <<'EOF'
"""Independent check of the inequality behind morse5bb: for random and near-optimal 5-point sets, the dual value at the set's own dependency never exceeds its energy; the proved target holds; then record ex8_6_2."""
import numpy as np; from morse5 import V,E,S,VS,s0,s1,i,j,g; from show import *; from ledger import rec
rng=np.random.default_rng(5); bad=0; m=1e9; n=0; tight=1e9
while n<3000:
    p=rng.normal(size=(5,3))*rng.choice([.45,.55,.65]) if n%2 else BEST+rng.normal(size=(5,3))*rng.choice([.01,.03,.08]) if n>1 else rng.normal(size=(5,3))*.5
    if n<=1: from morse5 import best; BEST=best.x.reshape(-1,3)
    d=((p[i]-p[j])**2).sum(1)
    n+=1
    if d.min()<s0 or d.max()>s1: continue
    lam=np.linalg.svd(np.vstack([p.T,np.ones(5)]))[2][-1]; assert abs((lam[i]*lam[j]*d).sum())<1e-9 and abs(lam.sum())<1e-9
    e=V(d).sum(); q=g(lam); bad+=q>e+1e-5; m=min(m,e); tight=min(tight,e-q)
print('tests with all pairs in the box; violations',bad,'lowest energy met',m,'smallest slack',tight); assert bad==0 and m>=-9.3297
P=read('ex8_6_2'); X=min([solx(P,z) for z in readsol('ex8_6_2').values()],key=lambda x:objective(P,x)); q=np.array(X).reshape(3,10).T; assert abs(E(q.ravel())-objective(P,X))<1e-9
r=rec('ex8_6_2',4.5*-9.3297,'numeric-cert','averaging over 5-atom subsets, E10>=4.5*E5; E5>=-9.3297 proved by interval search over the affine dependency of 5 points in 3-D (true E5=-9.2995)',x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','relgap','closed')})
EOF
.venv/bin/python morse5chk.py 2>&1 | tail -3; .venv/bin/python -c "
from common import table; T=table().set_index('name')
for n in T.index:
    if n.startswith(('ex8_6','kall_','ex8_3')) : print(n,T.nvars[n],T.primalbound[n],T.dualbound[n],T.relgap[n])" | awk '{if($5>1e-4)print}' | cut -c1-120
