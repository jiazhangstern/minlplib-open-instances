# recorded: popdynm200, popdynm50
cd .; cat > poprec.py <<'E'
import sys,re,json
from ledger import rec
# usage: poprec.py log...   records proved thresholds only
for f in sys.argv[1:]:
    m=re.search(r'RESULT N (\d+) stages (\d) T ([\d.]+) PROVED boxes (\d+)',open(f).read())
    if not m: print(f,'not proved'); continue
    N,J,T,b=m.groups(); n='popdynm'+N; T=float(T)
    try: old=json.load(open('results/%s.json'%n)).get('dual',0) or 0
    except Exception: old=0
    if T<=old: print(n,'already',old); continue
    rec(n,T*(1-1e-7),'numeric','stage-structured linear chain: given the exit rates, each stage is a bounded nonnegative combination of known curves; ties between stages dropped; branch and bound over the first %s exit rates in [0,inf) with second-order box bounds, running rounding-error bounds and weight limits from the first observation (popbb.cpp), %s boxes; checked against 60-digit values (popchk2.py, popchk3.py)'%(J,b)); print(n,'recorded',T)
E
for N in 50 100 200; do ./popbb $N 4 6500 runs/popdynm${N}_data.txt 150 2 > runs/popbb4_$N.log & done; wait; .venv/bin/python -W ignore poprec.py runs/popbb4_50.log runs/popbb4_100.log runs/popbb4_200.log 2>&1 | tail -4 | cut -c1-200
sleep 200; cat runs/popbb5_50.log; tail -1 runs/waterp_A.log; .venv/bin/python -c "
import json
for n in ('popdynm50','popdynm200'): r=json.load(open('results/%s.json'%n)); print(n,{k:r[k] for k in r if k in('dual','primal','relgap','closed','cls')})"
