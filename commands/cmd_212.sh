# recorded: waternd_hanoi
cd . && .venv/bin/python - <<'EOF'
from ledger import rec
r=rec('waternd_hanoi',6109620.4,'numeric','flows of the 3-loop network are affine in 3 loop variables; branching on them with perspective LP/MILP relaxations (HiGHS) proves no design costs less than 6109620.4; 400 random feasible designs respected',primal=6109620.9); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','relgap','closed')})
EOF
pkill -f "memlp.py 7 3"; pkill -f "waterc.py water 14000"; .venv/bin/python - <<'EOF'
s=open('memlp.py').read()
a=s.index("def pts("); b=s.index("def solve(")
s=s[:a]+'''def pts(n,rng,kind):
    X=np.empty((n,4)); X[:,0]=rng.uniform(U0,U1,n); X[:,1]=S1-(S1-S0_)*rng.random(n)**2; X[:,2]=rng.random(n)**rng.choice([.5,1,2],n); X[:,3]=.02+.98*rng.random(n)**rng.choice([1,2,4],n)
    for j,(l,h,p) in enumerate(((U0,U1,.12),(S0_,S1,.12),(1e-7,1-1e-6,.06),(.0202,1-1e-7,.06))):   # snap to the boundary often: polynomials misbehave at corners
        q=rng.random(n); X[q<p,j]=l; X[(q>=p)&(q<2*p),j]=h
        q=rng.random(n)<.1; w=(h-l)*.06*rng.random(q.sum()); X[q,j]=np.where(rng.random(q.sum())<.5,l+w,h-w)
    return X
'''+s[b:]
s=s.replace("marg=.3","marg=1.5").replace("X[o<1e8][:1200]","X[o<1e8][:2500]").replace("[:300]; Y=X[id]","[:1500]; Y=X[id]").replace(">=80: break",">=250: break").replace("for a in id:\n                    if all(abs(Y[a]-Y[b]).max()>.004 for b in keep)","for a in id:\n                    if all(abs(Y[a]-Y[b]).max()>.02 for b in keep)").replace("min(msg)>.05","min(msg)>-.6").replace("import numpy as np, math, sys, time, highspy;","import os; os.environ.setdefault('NUMBA_NUM_THREADS','4'); import numpy as np, math, sys, time, highspy;")
s=s.replace("Y=X[id]; oy=o[id]","Y=X[id]; oy=o[id]; Y=np.vstack([Y,X[o<1e8][:1500]]); oy=np.r_[oy,o[o<1e8][:1500]]")
open('memlp.py','w').write(s)
EOF
(nohup nice -n 0 .venv/bin/python -u memlp.py 7 3 400 3000 > runs/memlp.log 2>&1 &) ; sleep 100; tail -4 runs/memlp.log; uptime
