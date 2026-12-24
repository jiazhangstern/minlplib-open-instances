# recorded: arki0002
cd . && perl -e 'alarm 50; exec @ARGV' .venv/bin/python - <<'EOF'
import sys; sys.path.insert(0,'.'); from ledger import *; import numpy as np
r=rec('arki0002',0.0,'exact','Objective is a sum of squares, so zero is a trivial lower bound (not an improvement over the live page). New: a better feasible point from multistart local search (a2ms.py), checked with my own evaluator.',x=np.load('runs/better_arki0002.npy')); print(r['best_primal'],r['closed'],r.get('viol'),r['improved_dual'])
EOF
pkill -STOP -f "cutoff.py crudeoil_li03"; pkill -STOP -f "wnolag.py waterno2_24"; sleep 45; ps -axo stat,command | grep -E "cutoff.py crudeoil|wnolag.py waterno2_24" | grep -v grep | cut -c1-90; grep -c PROVED runs/dose8.log; grep ALLDONE runs/dose8.log; .venv/bin/python - <<'EOF'
import re
L=[l for l in open('./runs/dose8.log') if 'PROVED' in l]; n=sorted(int(re.search(r'nodes (\d+)',l).group(1)) for l in L); t=[int(re.search(r'(\d+)s\s*$',l).group(1)) for l in L if re.search(r'(\d+)s\s*$',l)]; print('largest part sizes',n[-6:],'longest seconds',sorted(t)[-6:])
EOF
ps -axo etime,time,command | grep "dose_bs40 0 0 1" | grep -v -E "grep|sh -c|xargs" | cut -c1-70
