# recorded: waterund36
cd .; .venv/bin/python -W ignore - <<'E' 2>&1 | grep -v ^first | cut -c1-400
from ledger import *
r=rec('waterund36',662.80637559,'numeric-cert','total water network in origin (tracer) form with the throughput limits of the units; ranges tightened by LPs and by removing outer parts until nothing is left below listed*(1-1e-6); 979 steps, each replayed in exact rational arithmetic (z/chkp.py) from the limits in the model file; the model data and starting limits are double precision')
print({k:r[k] for k in ('new_dual','best_primal','relgap','closed','cls')})
E
for f in pc27 pc36ctl; do grep -v ^first runs/w2/$f.log | tail -5 | cut -c1-190; echo; done
