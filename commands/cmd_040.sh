# recorded: ex8_6_1
cd . && .venv/bin/python - <<'EOF'
from ledger import *
# ex8_6_1: every pair lies in C(8,4) of the C(10,6) six-atom subsets, so E10 = sum_S E(S)/C(8,4) >= C(10,6)/C(8,4)*E6 = 3*E6
P=read('ex8_6_1'); assert not P.int and all(P.cl[k]==P.cu[k]==0 for k in range(45))
r=rec('ex8_6_1',-3*12.7120623,'theorem','averaging over 6-atom subsets, E10>=3*E6, with E6=-12.712062256 proved optimal in the literature (J. Glob. Optim. 2025, s10898-025-01476-7)'); print(r['new_dual'],r['listed_dual'],r['relgap'])
EOF
tail -1 runs/t256_cuts.log; cat runs/eg_eg_int_s.log | cut -c1-200
