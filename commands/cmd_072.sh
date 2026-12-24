# recorded: faclay30, faclay30h
cd . && cat SCRATCH | tail -4 | cut -c1-500; tail -4 runs/mcB.log | cut -c1-230; tail -2 runs/cumene.log | cut -c1-200; .venv/bin/python - <<'EOF'
from ledger import rec
for n,v,o in (('faclay30',8247.,7138+1109),('faclay30h',44965.,38554+6411)): assert v==o; r=rec(n,v,'exact','single-row layout: exact subset dynamic program (all 2^30 subsets, meet in the middle); objective reconstructed exactly from the model',optimal=True); print(n,r['new_dual'],r['closed'])
EOF
.venv/bin/python status.py; uptime | sed 's/.*load/load/'; df -h . | tail -1
