# recorded: wastepaper6
cd .; rm -f SCRATCH .venv/bin/python - <<'E'
import numpy as np
al=[.29,.13,.06,.15,.2,.17]; ga=[.74,.79,.71,.8,.7,.85]
sep=[2,1,3,4,0,5]; A=[2,3,4,3,3,7]; R=[0,1,2,5,6,3]; x=[.799211714,.103200692,.101361538,.9,.9,.1]
for e,k in ((al,'fibre'),(ga,'contaminant')):
    M=np.eye(6); b=np.zeros((6,2))
    for i in range(6):
        p=x[i]**e[sep[i]]
        for t,w in ((A[i],p),(R[i],1-p)):
            if t==0: b[i,0]+=w
            elif t==7: b[i,1]+=w
            else: M[i,t-1]-=w
    s=np.linalg.solve(M,b); print(k,'rejected %.6f accepted %.9g (times .649: %.6g)'%(s[1,0],s[1,1],s[1,1]*.649))
E
sed -i '' 's/it<60;it++/it<20000;it++/g' wp6.cpp; c++ -O3 -march=native -std=c++17 wp6.cpp -o wp6 2>&1 | grep error; ./wp6 6 1 1e-4 1 1.26374507193e-4 1 3000000; (for k in 1 2 3 4 5; do ./wp6 $k 6 1e-5 20 1.26374507193e-4 1 | tail -1; done; for pat in 0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30; do perl -e 'alarm 40; exec @ARGV' ./wp6 6 7 1e-5 30 1.26374507193e-4 1 0 $pat | tail -1 | sed "s/^/pattern $pat: /" | cut -c1-300; done) > runs/op/wp6_final.log; grep -c "COMPLETE.*unresolved 0" runs/op/wp6_final.log; grep -v COMPLETE runs/op/wp6_final.log | head -3; .venv/bin/python -W ignore - <<'E' | grep -v ^first
import sys; sys.path.insert(0,'.')
from ledger import *
L=open('runs/op/wp6_final.log').read().strip().split('\n'); assert len(L)==21 and all('COMPLETE' in l and 'unresolved 0' in l for l in L); b=min(float(l.split()[-1]) for l in L); print(b)
r=rec('wastepaper6',b,'numeric','two absorbing random walks on an ordered set of separators (policy-improvement argument); complete enumeration by branch and bound of all orders, orientations and routings with 1 to 6 separators; double precision')
print(r['closed'],r['relgap'])
E
