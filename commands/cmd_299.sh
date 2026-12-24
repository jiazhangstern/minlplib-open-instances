# recorded: transswitch0118p
cd .; cat > ts118ctl.py <<'E'
import os; os.environ['FINE']='1'
from tsobbt import *; import numpy as np
nm='transswitch0118p'; setup(nm,'sdp'); K=G['K']; P=G['P']; J=json.load(open('runs/tsobbt_%s.json'%nm)); S=dict(lo=dict(J['lo']),hi=dict(J['hi']),th={tuple(a):t for a,t in J['th']},z={int(a):v for a,v in J['z']})
X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)),float); Z={z:int(round(X[z])) for z in K.sw}; print('cost',objective(P,X),'violation',violation(P,X),'target',G['T'])
print('settled switches that disagree with the known design',[z for z,v in S['z'].items() if Z[z]!=v],'of',len(S['z']))
path=[z for z in Z if z not in S['z']]; r=np.random.default_rng(1); worst=-1e9
# every box on random paths to the known design must have a bound below its cost (ranges off: the plain model, where the design is feasible)
S0=state0()
for t in range(6):
    o=r.permutation(path)
    for d in (0,5,20,60,len(o)): lb=solve(model(S0,fx=tuple((z,Z[z]) for z in o[:d])))[1]; worst=max(worst,lb)
print('largest bound on the way to the known design',worst,'<= cost',worst<=objective(P,X))
E
RAYON_NUM_THREADS=1 .venv/bin/python -W ignore ts118ctl.py
.venv/bin/python -W ignore - <<'E' 2>&1 | tail -3
from ledger import rec
r=rec('transswitch0118p',129435.5046-1e-3,'numeric','chordal SDP with reverse-cone cuts, voltage/angle/switch ranges tightened under the target 129435.5046, then complete branch and bound on the switches (10426 nodes, none open); every range, bound and infeasibility certificate recomputed from multipliers; an independent first run at target 129435.4852 closed twice (2658 and 2628 nodes) (tsobbt.py, tsbb.py, relax3.py)'); print({k:r[k] for k in ('new_dual','best_primal','relgap','closed')})
E
.venv/bin/python -W ignore poprec.py runs/popbb6_100_13000.log 2>&1 | tail -1
