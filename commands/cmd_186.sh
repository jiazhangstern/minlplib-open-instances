# recorded: lop97ic
cd . && pkill -f "waterd.py waterz"; pkill -f "lop.py 7200"; sleep 2; tail -3 runs/lop_highs.log; tail -1 runs/lop.log | cut -c1-200
.venv/bin/python - <<'EOF'
import json,re
from show import *; from ledger import rec
L=[l for l in open('runs/lop_highs.log') if re.match(r'\s*[A-Z]?\s*\d+\s+\d+\s+\d+\s+[\d.]+%',l)]; t=re.findall(r'%\s+(-?[\d.]+)\s+(-?[\d.]+)',L[-1])[0]; print('log bound/primal',t)
P=read('lop97ic'); X=min([solx(P,z) for z in readsol('lop97ic').values()],key=lambda x:objective(P,x)); assert abs(objective(P,X)-float(t[1]))<1e-3
r=rec('lop97ic',float(t[0])*(1-1e-7),'numeric','exact linearisation of on/off times frequency, MILP by HiGHS, stopped at 4200 s; bound read from the solver log',x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
U=907.016995949839
json.dump({'open':[[2.0474,2.1134],[2.1134,2.2537],[2.2537,2.3940],[2.3940,2.5]],'done_min':U,'nmip':0,'nod':360114,'brk':{}},open('runs/waterz_state.json','w'))
EOF
(nohup nice -n 2 .venv/bin/python waterd.py waterz 14000 4 8e-5 resume > runs/waterd_z2.log 2>&1 &); sleep 25; cut -c1-220 runs/waterd_z2.log | tail -4
