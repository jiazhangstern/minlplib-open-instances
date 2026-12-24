# recorded: 4stufen, beuster
cd . && for f in "runs/membT.psi 1.0" "runs/memb3.psi 35" "runs/memb2.psi 25"; do set -- $(echo $f); perl -e 'alarm 100; exec @ARGV' ./memcert $1 $2 4 60 || { echo "FAILED $f"; exit 1; }; done && .venv/bin/python - <<'EOF'
from show import *; from ledger import rec
b=116326.8-4*1.0-1e-3; other=min(117699.759-1261.7590853-3*35,118901.518-2*1261.7590853-2*25,149756.4-1); assert other>b
for nm in ('4stufen','beuster'):
    P=read(nm); X=min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x))
    r=rec(nm,b,'numeric-cert','reduction to a 4-stage cascade with 2-d state (flow, solute); polynomial value functions from an LP, all stage inequalities proved by interval branch and bound (tolerance 1.0 per stage)'+('; designs with 1-3 stages bounded separately' if nm=='beuster' else ''),x=list(X)); print(nm,{q:r[q] for q in('listed_dual','new_dual','listed_primal','viol','relgap','closed')})
EOF
