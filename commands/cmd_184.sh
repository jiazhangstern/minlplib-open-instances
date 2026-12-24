# recorded: hydroenergy3
cd . && pkill -f "hydro.py hydroenergy3"; .venv/bin/python - <<'EOF'
from show import *; from ledger import rec
P=read('hydroenergy3'); X=max([solx(P,z) for z in readsol('hydroenergy3').values()],key=lambda x:objective(P,x)); b=745027.7532674096*(1+1e-7)
r=rec('hydroenergy3',b,'numeric','telescoping of flow x level: concave form plus separable squares (diagonal from an SDP), piecewise secants, tangent cuts, MILP by HiGHS',x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
cat runs/eg_eg_disc2_s.log | tail -5 | cut -c1-300; tail -2 runs/eg_eg_int_s.log | cut -c1-300; ls results | grep "eg_"
