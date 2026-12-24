# recorded: cesam2cent
cd . && tail -1 runs/cesam4_tight.log | cut -c1-200; .venv/bin/python - <<'EOF'
from ledger import *
n='cesam2cent'; r=rec(n,0.507958,'numeric','every nonconvex constraint rewritten as a one-variable exponential curve (logarithms), the rest linear plus entropy; own branch-and-bound on 17 curves with a separable Lagrangian bound evaluated in closed form per box (cesam4.py); 5215 random boxes around 80 true points, no bound above a true value',optimal=False); print({k:r[k] for k in ('new_dual','best_primal','relgap','closed')})
import json
lv=json.load(open('live_bounds.json'))
for n in ('wastepaper5','wastepaper6','multiplants_stg1','multiplants_stg1a','multiplants_stg1b'):
    r=json.load(open('results/%s.json'%n)) if os.path.exists('results/%s.json'%n) else {}; print(n,lv[n]['primals'][:2],[(d['bound'],d['solver'][:4]) for d in lv[n]['duals']],r.get('new_dual'),(r.get('how') or '')[:200])
EOF
.venv/bin/python peek.py wastepaper5 14 2>&1 | cut -c1-420
