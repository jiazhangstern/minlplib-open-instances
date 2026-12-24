# recorded: autocorr_bern55-41
cd . && perl -e 'alarm 60; exec @ARGV' .venv/bin/python - <<'EOF'
import sys; sys.path.insert(0,'.'); from ledger import *; from show import *
n='autocorr_bern55-41'; P=read(n); X=min([solx(P,z) for z in readsol(n).values()],key=lambda x:objective(P,x)); o=objective(P,X); print('listed point',o,'violation',violation(P,X),'integral',all(abs(X[j]-round(X[j]))<1e-12 for j in P.int),'variables',P.n); assert o==-338168 and violation(P,X)==0
r=rec(n,-338168,'exact','integer dynamic programming / exhaustive enumeration over spins',optimal=True); print(r['closed'],r['relgap'])
EOF
grep -n "autocorr_bern55-41" labels.py | cut -c1-200; (perl -e 'alarm 110; exec @ARGV' .venv/bin/python report.py > runs/report_new.log 2>&1; grep -E "CLOSED|literature of" runs/report_new.log | cut -c1-260) & (cd .; perl -e 'alarm 110; exec @ARGV' .venv/bin/python audit.py > runs/audit_new.log 2>&1; grep -A1 -E "dual beyond" runs/audit_new.log | cut -c1-250) & wait; cd .; .venv/bin/python -c "
import json; print(json.load(open('labels.json'))['autocorr_bern55-41'])"; date +%H:%M; for f in runs/cut_pooling*.log; do grep RESULT $f; done; tail -1 runs/cesam3.log | cut -c1-150; for f in runs/wur25_*.log; do grep -E 's\|' $f | tail -1 | cut -c1-150; done; tail -1 runs/mcbb_40.log; tail -1 runs/waterc_4.log | cut -c1-150
