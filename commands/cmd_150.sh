# recorded: ndcc16, ndcc16persp
cd . && grep -n "npy\|save\|\.sol" ledger.py | head; .venv/bin/python - <<'EOF'
from nl import *; from ledger import rec; import numpy as np
A=read('ndcc16'); B=read('ndcc16persp'); X=np.array(min([solx(A,z) for z in readsol('ndcc16').values()],key=lambda x:objective(A,x))); print(A.n,B.n,objective(A,X),violation(A,X))
K=len(A.int); F=A.n-2*K; f,w,z=X[:F],X[F:F+K],X[F+K:]; print('K',K,'B ints',min(B.int),max(B.int),len(B.int),'flows',F,B.n-3*K)
per=F//K; best=None
for perm in ('C','F'):
    s=f.reshape(K,per).sum(1) if perm=='C' else f.reshape(per,K).sum(0); y=np.r_[w,s,z,f]; v=violation(B,y); print(perm,v,objective(B,y))
    if best is None or v<best[0]: best=(v,y)
if best[0]<1e-7: r=rec('ndcc16persp',112.07147184085169,'numeric','hidden convexity (cones / harmonic means): tangent outer approximation, MILP by HiGHS',x=list(best[1])); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
EOF
