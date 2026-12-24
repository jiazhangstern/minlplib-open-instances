# recorded: var_con10
cd .; export RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -W ignore - <<'E'
from ledger import rec
r=rec('var_con10',444.207077-1e-6,'numeric','one of the 8 network copies kept (a relaxation: the copies share only the capacities), SDP with range tightening and reverse-cone cuts, branch and bound on the installation binaries (137 nodes, 5 choices settled by tightening); infeasibility certificates recomputed; leftover residual charged at size limits proved from the relaxation itself (sizes.py, largest 2.84) (cap1bb.py)'); print('var_con10',{k:r[k] for k in ('new_dual','relgap','closed')})
E
RLT=2 nohup nice -n 5 .venv/bin/python -W ignore qbb.py waterund25 9.9e-5 10000 3 > runs/qbb_25.log 2>&1 &
grep -n "tsobbt\|'th'\|json" tsbb.py | cut -c1-220; wc -l tsbb.py; sed -n '1,30p' tsbb.py | cut -c1-300
