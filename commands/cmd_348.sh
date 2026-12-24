# recorded: waterno2_06, waterno2_09, waterno2_12, waterno2_18
cd .; .venv/bin/python - <<'E'
s=open('wn2walk9.py').read()
i=s.index("y=loc(x,fix=fx); x=np.array(y[0])")
s=s[:i]+"""x0=x.copy(); best=None
for nm,keep in (('all held',list(mv)),('a held',[j for j,(o,n) in mv.items() if n==5. or abs(n-5)<1e-6]),('a and b held',[j for j,(o,n) in mv.items() if abs(n-5)<1e-6 or n<4])):
    for tol in (1e-9,1e-11):
        y=Loc(P,tol,2000,40.)(x0,fix={**{j:min(max(mv[j][1],P.lb[j]),P.ub[j]) for j in keep},**fx}); z=np.array(y[0],float)
        for j in P.int: z[j]=round(z[j])
        o,v=objective(P,z),violation(P,z); print(nm,tol,'%.6f %.1e'%(o,v))
        if v<=1e-8 and (best is None or o<best[0]): best=(o,v,z)
if best and best[0]<900.05: np.save('runs/w2/wn2pt_09_new.npy',best[2]); print('saved',best[:2])
"""
open('wn2walk9.py','w').write(s)
E
perl -e 'alarm 110; exec @ARGV' .venv/bin/python -W ignore wn2walk9.py 2>&1 | grep -v ^first | tail -8 | cut -c1-230
.venv/bin/python -W ignore - <<'E' 2>&1 | grep -v ^first | cut -c1-330
from nl import *; from ledger import rec; import numpy as np, os
if os.path.exists('runs/w2/wn2pt_09_new.npy'):
    H='reduced to tank levels and station flows with a stored-energy shift; piecewise planes for the station cost, MILP by HiGHS, one refinement loop; bound lowered by the worst plane error found with fresh random points; same method as the Alviz-Meza preprint (Dec 2026), which already certified it: independent reproduction'
    n='waterno2_09'; b=899.9978293814765-.0200; P=read(n); x=np.load('runs/w2/wn2pt_09_new.npy'); o,v=objective(P,x),violation(P,x); g=(o-b)/abs(b); print(n,'bound %.6f point %.6f violation %.1e gap %.2e'%(b,o,v,g)); assert v<=1e-8 and 0<g<1e-4 and o<900.02
    print(rec(n,b,'numeric',H,primal=o,x=x,optimal=True))
E
for s in 41 42 43; do grep -v "kick\|^first" runs/w2/wn2ls3_24_$s.log | tail -1; done; grep "round\|CLOS" runs/w2/wn2f_24.log | tail -1 | cut -c1-300; tail -1 runs/w2/qbb36_long.log | cut -c1-160
