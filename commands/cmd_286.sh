# recorded: kall_circlesrectangles_c6r29, kall_circlesrectangles_c6r39
cd . && .venv/bin/python - <<'EOF'
from ledger import *; from show import *
for n,why in (('kall_circlesrectangles_c6r29','box area at least 30.5344 already for the six circles and the unit square (98 width slabs, contact-direction branching with convex QP bounds and exact square rotation); target area 30.534547'),('kall_circlesrectangles_c6r39','contains every object of kall_circlesrectangles_c6r29 plus one rectangle, same box limits; same area bound 30.5344 (six circles and the unit square)')):
    P=read(n); x=min((solx(P,z) for z in readsol(n).values()),key=lambda x:objective(P,x)); O=objective(P,x); ob=[j for j,c in P.g.items() if c][0]
    row=[k for k in range(P.m) if P.J[k].get(ob) and P.cl[k]==P.cu[k] and len([1 for c in P.J[k].values() if c])==2][0]; off=P.cl[row]; assert P.J[row][ob]==1 and sorted(c for c in P.J[row].values() if c)==[-1,1]; r=rec(n,30.5344+off-1e-7,'numeric',why,x=x); print(n,off,{k:r[k] for k in ('new_dual','best_primal','relgap','closed')})
EOF
.venv/bin/python - <<'EOF'
from show import *
for n in ('kall_circlespolygons_c1p5b','kall_circlespolygons_c1p6a','kall_circlespolygons_c1p5a'):
    P=read(n); ax=[]; cons=[]
    for k in range(P.m):
        J={j:float(c) for j,c in P.J[k].items() if c}; e=P.con[k]
        if P.cl[k]==P.cu[k] and P.cl[k] not in(0.,1.): cons.append((P.cn[k],P.cl[k],s(e)[:70] if e and e[0]!='n' else '',{'x%d'%j:c for j,c in list(J.items())[:4]}))
        if e and e[0]=='+' and P.cu[k]>1e19 and P.cl[k]>.5: ax.append((P.cn[k],P.cl[k]**.5))
    print(n,P.n,P.m,'nonzero equalities',cons[:9],'distances',ax[:10]); x=min((solx(P,z) for z in readsol(n).values()),key=lambda x:objective(P,x)); print('   obj',objective(P,x),'ub rows',sorted({(round(P.cu[k],4)) for k in range(P.m) if 0<abs(P.cu[k])<1e9})[:14],[ (P.vn[j],P.lb[j],P.ub[j]) for j in range(P.n) if abs(P.ub[j])<1e9 and P.ub[j] not in (0.,1.)][:8])
EOF
