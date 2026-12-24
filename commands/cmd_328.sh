# recorded: water
cd .; perl -e 'alarm 100; exec @ARGV' .venv/bin/python -W ignore wdntree.py 1e-5 4 20 012 2>&1 | grep -v ^first | tail -2 | tee runs/op/water_final.log; .venv/bin/python -W ignore - <<'E' | grep -v ^first
from ledger import rec; from nl import *
P=read('water'); x=solx(P,readsol('water')['water.p3.sol']); r=rec('water',904.8931,'numeric','for fixed heads the cost is concave in the flows, so an optimum has its pipes above minimum diameter on a forest (extreme points); all 2224 such structures (816 spanning trees with source 1 at its limit or at 0, 592 two-tree splits) refuted at 904.8931 by branch and bound with an LP of tangent/secant cuts, heads up to the limits implied by the objective; with the cutoff above the optimum only the structure of the listed design survives; relaxation tested on 27,450 boxes around random real designs (wdn.py, wdntree.py, wdntest.py)',x=x,optimal=False); print(r['new_dual'],r['best_primal'],r['relgap'],r['closed'])
E
.venv/bin/python -W ignore shapes.py waterful2 14 | tail -6 | cut -c1-900; .venv/bin/python - <<'E'
import sys; sys.argv=['x']; sys.path.insert(0,'.')
from nl import *
P=read('waterful2'); S=readsol('waterful2'); x=min((solx(P,q) for q in S.values()),key=lambda x:objective(P,x) if violation(P,x)<1e-6 else 1e9); print(objective(P,x),violation(P,x))
for k in range(56):
    v=[j for j,c in P.J[k].items() if c]
    if x[k]>1e-9: print(k,'q %.5f'%x[k],'theta %.5g'%x[56+k],{j:P.J[k][j] for j in v},[ '%.4f'%x[j] for j in v])
for nm in ('e9','e65','e121','e177','e2','e1','e3'):
    k=P.cn.index(nm); print(nm,{j:round(c,4) for j,c in P.J[k].items() if c},P.cl[k],P.cu[k])
rows=[k for k in range(P.m) if P.cn[k][0]=='e' and 9<=int(P.cn[k][1:])<=121]; print(len(rows)); 
for k in rows[:3]+rows[55:59]: print(P.cn[k],{j:round(c,4) for j,c in P.J[k].items() if c},P.cl[k],P.cu[k])
E
