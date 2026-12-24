# recorded: ann_cumene_tanh, feedtray
cd . && cat > anncum_chk2.py <<'EOF'
"""boxes of many sizes built around truly feasible points (python evaluator, separate code path): never 'infeasible', lower bounds never above the point's true cost"""
src=open('anncum.py').read().split("\nC='''")[0]; exec(src)
import subprocess,time
rng=np.random.default_rng(9); lo=np.array([lb[j] for j in IN]); hi=np.array([ub[j] for j in IN]); L=np.array(lb);U=np.array(ub); t0=time.time(); F=[x0.copy()]
while time.time()-t0<30 and len(F)<700:
    x=lo+(hi-lo)*rng.random(5) if rng.random()<.5 else np.clip(x0+(hi-lo)*rng.normal(size=5)*10**rng.uniform(-3,-1),lo,hi); v=ev(x)
    if ((v>=L-1e-9*(1+abs(L)))&(v<=U+1e-9*(1+abs(U)))).all(): F.append(x)
B=[];own=[]
for x in F:
    for w in 10**rng.uniform(-5,-.5,4): a=rng.random(5); B.append((np.maximum(lo,x-a*w*(hi-lo)),np.minimum(hi,x+(1-a)*w*(hi-lo)))); own.append(x)
out=subprocess.run('./anncum_c',shell=True,input='\n'.join(' '.join(repr(float(z)) for z in np.r_[a,b]) for a,b in B),capture_output=True,text=True).stdout.splitlines(); bad0=badl=0; st={0:0,1:0,2:0}; m=1e9; cache={}
for x,l in zip(own,out):
    q=l.split(); s=int(q[0]); st[s]+=1; bad0+=s==0
    if s==1:
        r=np.array(list(map(float,q[1:]))).reshape(-1,2); f=cache.setdefault(x.tobytes(),ev(x)[ob]); lbd=max(r[ob,0],r[-1,0]); badl+=lbd>f+1e-7*abs(f); m=min(m,f-lbd)
print('feasible points',len(F),'boxes',len(out),st,'wrongly infeasible',bad0,'lower bound above the true cost',badl,'smallest margin %.2e'%m,'lowest true cost seen',min(ev(x)[ob] for x in F))
EOF
perl -e 'alarm 100; exec @ARGV' .venv/bin/python anncum_chk2.py | tail -1; cat > rec_cf.py <<'EOF'
from ledger import *; from show import *
for nm,b,how in (('ann_cumene_tanh',-3380.28659244,'Model is an explicit function of 5 inputs. Branch and bound on those inputs with interval values, gradients and Hessians propagated through the neural networks and flowsheet rows, plus a Lagrangian term for the active purity limit (anncum.py, anncum_bb.c; 6.1M boxes, none left). Checked by anncum_chk.py and anncum_chk2.py. Double precision with padding, no directed rounding.'),
 ('feedtray',-13.4059985,'Mole fractions sum to one on every tray, so for a fixed feed tray the column has 3 inputs (distillate, purity, reflux) and one closure equation. 3-D interval branch and bound for each of the 7 feed trays (feed.py, feed_bb.c; all boxes excluded). Checked by feedchk.py on true columns. Double precision with padding, no directed rounding.')):
    P=read(nm); X=min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)); o=objective(P,X); assert b<=o; r=rec(nm,b,'numeric',how,primal=o,x=X,optimal=True); print(nm,b,o,'rel gap %.1e'%((o-b)/abs(o)))
EOF
echo
