# recorded: acopf_case1354pegase_qcqp
cd . && .venv/bin/python - <<'EOF'
from ledger import *
n='acopf_case1354pegase_qcqp'; r=rec(n,74062.04266,'rigorous','chordal semidefinite relaxation (656 blocks, largest clique 13); bound evaluated in exact rational arithmetic from the multipliers (exactchk.py), repeated with another elimination order (74062.0372); variable ranges from propagation with outward slack',optimal=False); print({k:r[k] for k in ('new_dual','best_primal','relgap','closed')})
EOF
sysctl -n hw.memsize | awk '{print $1/2^30" GB"}'; memory_pressure 2>/dev/null | tail -1; ps -Ao pid,rss,pcpu,etime,command -r | head -16 | cut -c1-140; OMP_NUM_THREADS=1 nohup .venv/bin/python lncobj.py powerflow2736spp sdp > runs/lnc_2736spp_sdp.log 2>&1 &
sleep 2; cd .; tail -1 runs/acopf3_6515.log | cut -c1-200; tail -1 runs/waterc_4.log | cut -c1-200; tail -1 runs/wur25_1.log | cut -c1-140
