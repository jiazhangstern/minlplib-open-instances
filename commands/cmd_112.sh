# recorded: faclay35
cd . && cat runs/srdp35.log; ls -la SCRATCH | head; .venv/bin/python - <<'EOF'
import re
o=open('runs/srdp35.log').read(); v=int(re.search(r'OPT (\d+)',o).group(1)); off=69439-61074; print('DP optimum',v,'-> objective',v+off,'listed 69439')
if v+off==69439:
    from ledger import rec
    r=rec('faclay35',69439.,'exact','single-row layout: exact subset dynamic program over all 2^35 subsets (meet in the middle, layers streamed to disk); objective reconstructed exactly from the model',optimal=True); print(r['closed'],r['listed_dual'],r['new_dual'])
EOF
.venv/bin/python - <<'EOF' 2>&1 | cut -c1-500
from show import *; from collections import Counter
P=read('csched2a'); L=[(tuple(sorted(Counter(P.J[k].values()).items()))[:4],P.cl[k],P.cu[k]) for k in range(P.m)]; print(Counter((len(P.J[k]),P.cl[k],P.cu[k]) for k in range(P.m)).most_common(12)); print(s(P.obj)[-300:]); print('bounds x28..',P.lb[28:34],P.ub[28:34],'x0',P.lb[0:3],P.ub[0:3],'T',P.lb[56],P.ub[56])
print([({j:c for j,c in P.J[k].items() if c} if len(P.J[k])<9 else len(P.J[k]),P.cl[k],P.cu[k]) for k in (0,5,20,30,60,90,136)])
P=read('csched2'); print([(k,s(P.con[k])[-300:],{j:c for j,c in P.J[k].items() if c},P.cl[k],P.cu[k]) for k in range(P.m) if P.con[k] and P.con[k][0]!='n'][:3],P.g if isinstance(P.g,dict) else [j for j,c in enumerate(P.g) if c])
EOF
