# recorded: kall_circlesrectangles_c6r1
cd . && .venv/bin/python - <<'EOF'
from show import *; from ledger import rec
L=open('runs/c6r_t.grid').read().split('\n')[:-1]; g=[tuple(map(float,l.split())) for l in L]; assert all(a[1]==b[0] for a,b in zip(g,g[1:])) and g[0][0]<=22.839378591597793/4 and g[-1][1]>=30.4035588/3.4; print('width slabs contiguous, range ok')
A=30.4035588
for nm,k in (('kall_circlesrectangles_c6r1',133),('kall_circlesrectangles_c6r29',283),('kall_circlesrectangles_c6r39',466)):
    P=read(nm); X=min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)); off=-P.cl[k]
    r=rec(nm,A-off-1e-7,'numeric','relaxation to the six circles only: min box area proved >= 30.4035588 by branching on contact directions with convex QP bounds (46,714 nodes, 61 width slabs)',x=list(X)); print(nm,{q:r[q] for q in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
