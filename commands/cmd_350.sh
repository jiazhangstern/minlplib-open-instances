# recorded: waterund32
cd .; .venv/bin/python -W ignore - <<'E' 2>&1 | grep -v ^first | cut -c1-300
from ledger import *
for n,b in (('waterund28',1809.370075),('waterund32',579.931787)):
    r=rec(n,b,'numeric-cert','total water network in origin (tracer) form with the throughput limits of the units; one linear program, its bound recomputed from the multipliers in exact rational arithmetic; model data in double precision'); print(n,{k:r[k] for k in ('listed_dual','new_dual','best_primal','relgap','closed','improved_dual')})
E
sleep 25; for f in pc27b; do grep -v ^first runs/w2/$f.log | tail -2 | cut -c1-190; done
