from ledger import *; from show import *; import json,os
lb=json.load(open('live_bounds.json')) if os.path.exists('live_bounds.json') else {}
def best(nm): P=read(nm); X=min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)); return P,X,objective(P,X)
P,X,o=best('parabol_p'); assert violation(P,X)<1e-8
rec('parabol_p',2.316130138938863,'numeric','Heat equation eliminated exactly to 192 boundary states. State ranges proved step by step by LPs with dual-checked bounds; the second root of the boundary quadratic excluded before the last step and treated as its own case there. Branch and bound (199+3 boxes) over 8 concave directions, each node a full Lagrangian dual whose value is recomputed from the multipliers (parabrng.py, parabn.py, checks in parabchk.py). Double precision, not interval arithmetic.',primal=o,x=X,optimal=True)
hw='SDP relaxation (W=vv^H, one block per network copy) with branch and bound on the install binaries; dual value recomputed after projection onto the dual cone, leftover residual charged with every lifted quantity assumed at most 10 per unit (largest seen about 3) (capsdp.py)'
for nm,b in (('deb10',198.50763696808093),('var_con5',273.74518576770487),('var_con10',440.46152834474884)):
    P,X,o=best(nm); assert b<o; rec(nm,b,'numeric',hw,primal=o,x=X); print(nm,b,o,'rel gap %.2e'%((o-b)/abs(o)),'best live',{k:v for k,v in (lb.get(nm) or {}).items()} if isinstance(lb.get(nm),dict) else lb.get(nm))
