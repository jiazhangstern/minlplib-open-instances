# recorded: multiplants_stg1, multiplants_stg1a, multiplants_stg1b
cd .; (.venv/bin/python -W ignore mplo.py 0.9999 40 2>&1 | grep RESULT | cut -c1-120) & (.venv/bin/python -W ignore mplo.py 0.99999 40 2>&1 | grep RESULT | cut -c1-120) & (.venv/bin/python -W ignore mplotest.py 7 45 2>&1 | grep -v ^first | tail -1) & wait
.venv/bin/python -W ignore - <<'E' 2>&1 | grep -v ^first
import sys; sys.path.insert(0,'.')
from ledger import *
H='Final stage makes all three products with at most three changeovers, so each is one campaign per cycle and its holding cost has an exact lower bound d*R/(R-d)*gap^2. '
for n,l,f,h in (('multiplants_stg1',355.086638664495,1.00006,'All 19,404 slot patterns (modulo rotation) bounded: 19,375 by the gap relaxation, 28 by branching on slot lengths, the last (the listed pattern) by branching with range tightening in 251 nodes; negative controls and 573 feasible plans of the original model confirm no wrong pruning.'),
 ('multiplants_stg1a',390.965522260765,1.00002,'All 14,400 slot patterns (modulo rotation) bounded by the gap relaxation in 16,774 linear programs; 3,000 feasible plans of the original model confirm no wrong pruning.'),
 ('multiplants_stg1b',471.749646364385,1.00001,'All 38,880 slot patterns (modulo rotation) bounded: 38,500 by the gap relaxation and 380 by branching on slot lengths; 3,000 feasible plans of the original model confirm no wrong pruning.')):
    r=rec(n,l*f+1e-6,'numeric',H+h); print(n,r['new_dual'],r['best_primal'],r['relgap'],r['closed'])
E
