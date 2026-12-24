# recorded: kall_ellipsoids_tc05a
cd .; pkill -f "ell2p.py 32.1"; .venv/bin/python -W ignore - <<'E' 2>&1 | grep -v ^first | cut -c1-600
import sys; sys.path.insert(0,'.')
from ledger import *
P=read('kall_ellipsoids_tc05a'); print('lower bounds of the root variables',sorted({round(P.lb[j],4) for j in range(240,255)}),'of the lower extents',sorted({P.lb[j] for j in range(434,449)}))
if min(P.lb[j] for j in range(240,255))>=0 and min(P.lb[j] for j in range(434,449))>=0:
    r=rec('kall_ellipsoids_tc05a',31.9,'numeric','two largest ellipsoids alone (semi-axes 2,1.5,1 and 1.5,1,0.7): every box holding both with a separating plane has volume above 31.9. Branch and bound over plane normal and orientation (5 dimensions) with worst-case bounds over balls of directions (ell2p.py); true minimum of the relaxed two-body problem 31.973; target 32.1 is correctly not proved.'); print(r['new_dual'],r['best_primal'],r['relgap'])
E
grep -v ^first runs/op/chpfix.log | tail -2| cut -c1-300; tail -1 runs/qbb_27c.log | cut -c1-150; for f in tsang tsang2; do grep -E "round|END" runs/op/$f.log | grep -v "not solved" | tail -2 | cut -c1-170; tail -1 runs/op/$f.log | cut -c1-100; done
