# recorded: optcdeg2
cd . && .venv/bin/python - <<'EOF'
from ledger import *; from ocfull import model
import numpy as np
from show import *
P=read('optcdeg2'); x=min((solx(P,z) for z in readsol('optcdeg2').values() if violation(P,solx(P,z))<1e-9),key=lambda x:objective(P,x))
r=rec('optcdeg2',293.8703,'numeric','two-state control problem: speed and position ranges propagated from the fixed start and end, then a separable Lagrangian bound with the true v^2, valid for any multipliers; re-evaluated from the raw rows by separate code (293.87033554)',x=x); print({k:r[k] for k in ('new_dual','best_primal','relgap','closed')})
import json,os
for n in ('deb10','var_con5','var_con10','deb6'):
    lv=json.load(open('live_bounds.json')).get(n,{}); z=json.load(open(f'results/{n}.json')) if os.path.exists(f'results/{n}.json') else {}
    print(n,'live',[(d['bound'],d['solver']) for d in lv.get('duals',[])],'primal',lv.get('primals'),'mine',z.get('new_dual'),z.get('relgap'),str(z.get('how'))[:90])
EOF
sed -n 1,60p capsdp.py | cut -c1-260; ls runs | grep -i "caps\|deb\|varcon\|var_con"; tail -1 runs/wp6.log | cut -c1-160; tail -1 runs/waterc_4.log | cut -c1-140
