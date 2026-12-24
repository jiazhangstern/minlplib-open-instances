# recorded: deb10, var_con5
cd .; .venv/bin/python -W ignore - <<'E'
from ledger import rec
r=rec('deb10',209.410720-1e-6,'numeric','SDP relaxation, one block per network copy; branch and bound on the installation binaries (335 nodes, 8 choices left), each remaining choice settled by range tightening that alternates between the two copies and passes proved capacity ranges and least cost between them. Dual values and infeasibility certificates recomputed from projected multipliers; every lifted quantity proved at most 4 (sizes.py), residual charged at 10 (cap2.py)'); print('deb10',{k:r[k] for k in ('new_dual','relgap','closed')})
r=rec('var_con5',278.140530-1e-6,'numeric','one of the 8 network copies kept (a relaxation: the copies share only the capacities), SDP with range tightening and reverse-cone cuts, branch and bound on the installation binaries (89 nodes, 3 choices settled by tightening); infeasibility certificates recomputed; leftover residual charged at size limits proved from the relaxation itself (sizes.py, largest 2.69) (cap1bb.py)'); print('var_con5',{k:r[k] for k in ('new_dual','relgap','closed')})
E
.venv/bin/python - <<'E'
from show import *
for n in ('pooling_digabel19','pooling_epa3','waterund25','waterund27','chp_shorttermplan2d','transswitch2736spp','heatexch_gen2'):
    try: P=read(n); print(n,'vars',P.n,'rows',P.m,'integer',len(P.int),'nonlinear rows',sum(1 for k in range(P.m) if P.con[k] and P.con[k][0]!='n'),'nonlinear objective',bool(P.obj and P.obj[0]!='n') if hasattr(P,'obj') else '')
    except Exception as e: print(n,'ERR',str(e)[:100])
E
ls runs | grep -iE "digabel19|epa3|waterund25|und27|chp" | head -20; tail -3 runs/cap1bb_10c.log | cut -c1-160
