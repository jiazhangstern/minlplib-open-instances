# recorded: eq6_1
cd . && ./eq61 runs/eq61.dat 671.5 4 100 20000 | grep -v "/20000" | cut -c1-260 | tail -5; ./eq61 runs/eq61.dat 700 4 60 20000 | grep "DONE\|UNF\|^x" | cut -c1-300; .venv/bin/python - <<'EOF'
from show import *; from ledger import rec
P=read('eq6_1'); X=min([solx(P,z) for z in readsol('eq6_1').values()],key=lambda x:objective(P,x)); b=670.6605757426801-2e-6
r=rec('eq6_1',b,'numeric','8-circle layout: branching on the direction of each pair, convex QP bounds (dual active set), 354,883 nodes; control run with a higher threshold finds the listed optimum',x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
grep LB runs/ghg2b.log | tail -3 | cut -c1-200; tail -2 runs/gasnet2.log | cut -c1-100
