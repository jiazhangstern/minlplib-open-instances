# recorded: pooling_digabel19, waterund25
cd .; .venv/bin/python -W ignore - <<'E'
from ledger import rec
r=rec('waterund25',410.594739,'numeric','range tightening and branch and bound on 20 variables that occur in every product (3551 boxes, none left, 564 s): LP relaxation with McCormick rows plus the redundant rows outlet concentration * outflow balance; no feasible point costs at most 410.59474. Every bound and every infeasibility recomputed from the LP multipliers (qbb.py, RLT=2)'); print('waterund25',{k:r[k] for k in ('new_dual','relgap','closed')})
r=rec('pooling_digabel19',-4539.91222,'numeric','one LP: the model is rewritten with inflow proportions (pq form) for the 8 pools that have a flow balance, the other 2 keep their quality variables; McCormick relaxation of the products gives -4539.912215, the known value to 7e-9. Bound recomputed from the LP multipliers and confirmed by two other LP algorithms (qbb.py with PQ=1, poolpq.py)'); print('pooling_digabel19',{k:r[k] for k in ('new_dual','relgap','closed')})
E
pkill -f "qbb.py pooling_digabel19"; sleep 4; tail -3 runs/qbb_27.log | cut -c1-200; tail -1 runs/tsbb_0118p.log | cut -c1-150;  tail -1 runs/tsbb2_0118r.log | cut -c1-150
