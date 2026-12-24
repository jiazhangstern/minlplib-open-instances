# recorded: ghg_2veh
cd .; cp results/ghg_2veh.json results/ex8_1_5.json bak_1224/; .venv/bin/python -W ignore - <<'E' 2>&1 | grep -v ^first | cut -c1-500
from ledger import *
r=rec('ghg_2veh',7.770515997,'numeric','one split distance decouples the two vehicles; 189 four-dimensional design problems solved by interval/mean-value branch and bound (ghg.cpp, ghg2dp.py), combined over 58 cells covering every split in [0,200]; engine polynomials matched to the model for both vehicles, listed objective reproduced at the listed split; double precision. Replaces an earlier SCIP-based proof.')
print({k:r[k] for k in ('new_dual','cls','best_primal','relgap','closed')})
E
cat pq/s50_10.log | tail -8 | cut -c1-260; date; grep "delta" runs/scipw_*.log | cut -c1-280; grep -v ^first runs/w2/pw28_w.log | tail -2 | cut -c1-200
