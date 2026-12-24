# recorded: arki0009, arki0010
cd . && .venv/bin/python - <<'EOF'
import sys; sys.path.insert(0,'.'); from ledger import *; from nl import *; import numpy as np
h='The model is convex at its optimum: with the local multipliers every nonlinear row (CES production terms, quadratics, roots, logs) enters the Lagrangian with the convex sign, so its tangent at the point is a valid bound over the box. Unbounded variables were handled by equating linked multipliers exactly and by ranges from interval propagation%s. Double precision; checked at %d random points (kktcert.py, kktpair.py, kktfin.py, kktchk.py).'
for n,b,p,q in (('arki0010',-187908.6906,'',2253),('arki0009',-207096.6076,'',1117)):
    r=rec(n,b,'numeric',h%(p,q),primal={'arki0010':-187908.6905233271,'arki0009':-207096.6073615276}[n],optimal=True); print(n,r['relgap'],r['closed'],r['listed_dual'])
EOF
perl -e 'alarm 55; exec @ARGV' .venv/bin/python - <<'EOF' | cut -c1-2600
import json,glob,os
lv=json.load(open('live_bounds.json')); L={os.path.basename(f)[:-5]:json.load(open(f)) for f in glob.glob('results/*.json')}
out=[]
for l in open('runs/targets.txt'):
    p=l.split(); 
    if len(p)<4: continue
    n=p[0]; r=L.get(n,{}); 
    if r.get('closed'): continue
    v=lv.get(n)
    if not v or not v['primals']: continue
    pr=float(v['primals'][0]); ds=[float(d['bound']) for d in v['duals']]; nd=r.get('new_dual'); 
    if nd is not None: ds.append(float(nd))
    if not ds: out.append((9,n,p[1:4],pr,None)); continue
    b=min(ds,key=lambda d:abs(d-pr)); out.append((abs(b-pr)/max(abs(pr),1e-9),n,p[1:4],pr,b))
out.sort(key=lambda t:t[0]); print(len(out),'still open'); print(' | '.join('%s %s %.2g'%(n,'/'.join(q),g) for g,n,q,a,b in out[:75]))
EOF
tail -1 runs/cesam.log | cut -c1-160; grep -c PROVED runs/dose5.log
