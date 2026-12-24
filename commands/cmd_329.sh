# recorded: ghg_3veh
cd .; sed -i '' 's/A=np.asarray(activity(P,X))/A=[activity(P,k,X) for k in range(P.m)]/' ghgchk3.py; .venv/bin/python -W ignore ghgchk3.py | grep -v ^first; .venv/bin/python -W ignore - <<'E' | grep -v ^first
import sys; sys.path.insert(0,'.')
from ledger import *
r=rec('ghg_3veh',7.753308190,'numeric','decomposition over the two cut distances: 794 four-dimensional design problems solved by interval/mean-value branch and bound, combined over a covering of all cut pairs; checked on 4.8 million random designs and 3000 full model points; evaluated in double precision')
print(r['closed'],r['relgap'],r['best_primal'])
r=rec('wastepaper6',1.26361869742e-4,'numeric','two absorbing random walks on an ordered set of separators (policy-improvement argument); complete enumeration by branch and bound of all orders, orientations and routings with 1 to 6 separators; double precision')
print(r['closed'],r['relgap'],r['best_primal'],r['listed_dual'])
E
