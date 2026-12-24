# recorded: waterund27
cd .; export PYTHONPATH=.; cat > z/mut5.py <<'E'
import sys; import chk,numpy as np
m=chk.setup(sys.argv[1]); r=np.random.default_rng(5); L=chk.D['log']; bv=list(chk.bv); K=[k for k in range(m) if L[k][2][0]=='shv']; A=[];B=[]
for k in r.choice(K,40,replace=False):
    k=int(k); l,u,e=L[k]; i=bv.index(e[1]); o=chk.step(k)[3]; l2,u2=l.copy(),u.copy(); d=.5*(u[i]-l[i]); 
    if e[2]>0: u2[i]+=d
    else: l2[i]-=d
    L[k]=(l2,u2,e); q=chk.step(k); L[k]=(l,u,e); (A if q[1] else B).append((o,q[3]))
print('accepted when enlarged:',len(A),'original margins',np.round(sorted(a[0] for a in A),4).tolist(),'margins after',np.round(sorted(a[1] for a in A),4).tolist()); print('rejected:',len(B),'original margins',np.round(sorted(a[0] for a in B),4).tolist())
E
perl -e 'alarm 58; exec @ARGV' .venv/bin/python -W ignore z/mut5.py runs/w2/pc_waterund27_e6.pkl 2>&1 | grep -v ^first | cut -c1-700; .venv/bin/python -W ignore - <<'E' 2>&1 | grep -v ^first | cut -c1-400
from ledger import *
r=rec('waterund27',556.67460595,'numeric-cert','total water network in origin (tracer) form with the throughput limits of the units; ranges tightened by LPs and by removing outer parts until nothing is left below listed*(1-1e-6); 1247 steps, each replayed in exact rational arithmetic (z/chkp.py) from the limits in the model file; the model data and starting limits are double precision')
print({k:r[k] for k in ('listed_dual','new_dual','best_primal','relgap','closed','cls')})
E
grep -v ^first runs/w2/pc28.log | tail -1 | cut -c1-160; ps -o state=,pcpu= -p 61806
