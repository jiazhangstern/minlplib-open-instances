# recorded: pooling_sppa0stp
cd . && .venv/bin/python - <<'EOF'
import json; from split import give,keep
g=[n for n in give if n!='pooling_sppa0stp']; assert len(g)==79 and len(keep)==80
json.dump({'date':'2026-12-22','folder':'../proofs/second','handed_over':g,'kept':keep},open('handed_over.json','w'),indent=0)
from ledger import *; from show import *
n='pooling_sppa0stp'; P=read(n); d={l.split()[0]:float(l.split()[1]) for l in open('results/sol/%s.sol'%n) if len(l.split())>1}; x=solx(P,d)
r=rec(n,-35812.33361,'solver','contains every column, row and objective term of pooling_sppa0pq exactly (twinrow.py), so the live ANTIGONE bound of that twin holds here; Gurobi closes the tp twin at -35812.36936 as well. Transfer, not a new computation',x=x,optimal=True); print({k:r[k] for k in ('new_dual','best_primal','relgap','closed','viol')})
EOF
ls -la results/sol/pooling_sppa0stp.sol | cut -c20-90
D=../proofs/second; find $D -name "pooling_sppa0stp*" | sed "s#$D/##"; find $D -name "pooling_sppa0stp*" -delete
.venv/bin/python - <<'EOF'
import csv,json
D='../proofs/second/'; R=list(csv.DictReader(open(D+'instances.csv'))); R=[r for r in R if r['instance']!='pooling_sppa0stp']; w=csv.DictWriter(open(D+'instances.csv','w',newline=''),R[0].keys()); w.writeheader(); w.writerows(R); j=json.load(open(D+'live_bounds.json')); j.pop('pooling_sppa0stp'); json.dump(j,open(D+'live_bounds.json','w'),indent=1); print(len(R),len(j))
EOF
(.venv/bin/python report.py 2>&1 | tail -4 | cut -c1-300) & (.venv/bin/python audit.py 2>&1 | tail -4 | cut -c1-300) &
printf '%s\n' a5 b0 b2 b5 c0 c1 c3 | xargs -P 4 -I{} sh -c 'for v in pq tp; do .venv/bin/python twinrow.py pooling_spp{} $v stp 2>&1 | tail -3 | cut -c1-220 | tr "\n" "|"; echo; done'; wait
