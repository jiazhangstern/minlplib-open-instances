# recorded: deb6
cd .; .venv/bin/python -W ignore - <<'E'
from ledger import rec
r=rec('deb6',201.738715-1e-6,'numeric','one of the 6 network copies (copy 2) already forces the whole cost: SDP relaxation of that copy, apparent-power square roots linearised using the fixed power factor and sign of each load, branch and bound on the installation binaries (75 nodes, none left). Dual values and infeasibility certificates recomputed from projected multipliers; leftover residual charged at size limits that are themselves proved from the relaxation (sizes.py, largest 5.83) (cap1bb.py)'); print('deb6',{k:r[k] for k in ('new_dual','relgap','closed')})
E
sleep 45; cat runs/cap1bb_5c.log | tail -3 | cut -c1-200; tail -3 runs/cap2_deb10.log | cut -c1-220; tail -1 runs/tsobbt_0118p.log | cut -c1-120; uptime
