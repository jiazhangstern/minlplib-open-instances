# recorded: chp_shorttermplan2d
cd .; .venv/bin/python -W ignore - <<'E' 2>&1 | grep -v ^first
from ledger import *
r=rec('chp_shorttermplan2d',481761.0,'numeric','Two steps. (1) Lagrangian split by unit at fixed prices gives 481731.529; every one of the 528 single on/off changes raises it by at least 29.59 (mixed-integer programs per unit, chpfix.py), so any solution cheaper than 481761.1 uses the listed on/off schedule. (2) With that schedule, load ranges are shrunk by linear programs under a cost limit and the performance curves replaced by tight convex hulls on the smaller ranges (chpobb.py): no solution costs less than 481767.94. Checks: SCIP on 44 sampled flips; 2,011,956 random true operating points satisfy all cuts; last linear program re-solved with SCIP and its bound rebuilt from the dual values; a run with the cost limit above the listed cost does not produce a proof.')
print(r['name'],r['new_dual'],r['best_primal'],'gap %.3e'%r['relgap'],'closed',r['closed'])
E
grep -E "round|first|END" runs/op/tsang_B.log | grep -v "not solved" | tail -3 | cut -c1-170; ps -Ao pid,etime,command | grep "tsang.py" | grep -v grep | head -1 | cut -c1-90
