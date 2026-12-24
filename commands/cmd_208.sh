# recorded: kall_circlespolygons_c1p5b, kall_circlespolygons_c1p6a
cd . && .venv/bin/python - <<'EOF'
from show import *; from ledger import rec
for nm,k,A in (('kall_circlespolygons_c1p5b',631,16.8762),('kall_circlespolygons_c1p6a',904,18.3023)):
    P=read(nm); X=min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)); r=rec(nm,A+P.cl[k]-1e-7,'numeric','relaxation: every hexagon replaced by its inscribed circle (r=0.72487); min box area proved >= %g by contact-direction branching'%A,x=list(X)); print(nm,{q:r[q] for q in('listed_dual','new_dual','listed_primal','viol','relgap')})
EOF
.venv/bin/python - <<'EOF' | cut -c1-330
from show import *
P=read('kall_ellipsoids_tc02b'); nz=lambda r:{j:float('%.6g'%c) for j,c in r.items() if c}; X=min([solx(P,z) for z in readsol('kall_ellipsoids_tc02b').values()],key=lambda x:objective(P,x))
for k in list(range(0,10))+list(range(46,128)):
    if k<P.m: print(k,'%.7g'%P.cl[k],s(P.con[k])[:290] if P.con[k][0]!='n' else 'L',nz(P.J[k]),'%.7g'%P.cu[k])
print([round(v,4) for v in X]); print([(j,P.lb[j],P.ub[j]) for j in range(P.n) if j>=39])
EOF
tail -2 runs/polyrun.log; tail -2 runs/pack_c6c.log | cut -c1-130
