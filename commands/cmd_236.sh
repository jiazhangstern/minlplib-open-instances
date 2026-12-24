# recorded: pindyck
cd . && cp runs/pind_bd.pkl results/pindyck_ranges.pkl 2>/dev/null; .venv/bin/python - <<'EOF'
import sys; sys.path.insert(0,'.'); from ledger import *; from show import *
nm='pindyck'; P=read(nm); X=min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)); o=objective(P,X)
rec(nm,o-1e-6,'solver','Profit is a function of the 16 prices only. SCIP dual bounds give ranges for all prices and states of any path at least as good as the listed one (pindob.py); on the price box, split into 69 pieces, interval Hessians are negative definite wherever the states can lie, so profit is concave along every segment from the listed stationary path (pindprove.py). Checked by pindchk.py. Ranges rest on SCIP tolerances, Hessians on double precision without directed rounding.',primal=o,x=X,optimal=True); print(nm,o)
EOF
cat > runs/dose_all.sh <<'EOF'
cd .
for a in 0 1 2 3; do for b in 0 1 2 3; do for c in 0 1 2 3; do [ $a -le $b ] && [ $b -le $c ] && echo "$a $b $c"; done; done; done | xargs -P 4 -I{} sh -c 'nice -n 3 ./dose_bb {} 173.965 3000 >> runs/dose_all.log'
echo ALLDONE >> runs/dose_all.log
EOF
rm -f runs/dose_all.log; (nohup sh runs/dose_all.sh > /dev/null 2>&1 &); cat > dosepol.py <<'EOF'
"""polish local optima of dosemin2d (three shots) from many starts and test the box bounds on them"""
from dose import *; import subprocess,sys; from scipy.optimize import minimize,linprog
rng=np.random.default_rng(int(sys.argv[1])); C=np.array(C); from scipy.special import ndtr
def Dv(w,r): a=C[w]; return a[0]+a[1]*ndtr(a[2]+a[3]*r)-a[4]*ndtr(a[5]+a[6]*r)
def lp(ws,pos):
    A=np.array([Dv(w,np.hypot(pts[:,0]-q[0],pts[:,1]-q[1])) for w,q in zip(ws,pos.reshape(3,2))]); c=np.array([TOT[w] for w in ws])-A.sum(1); r=linprog(c,A_ub=np.r_[-A.T,A.T],b_ub=np.r_[-np.ones(85),2*np.ones(85)],bounds=[(0,1.8)]*3,method='highs'); return r,A
best=(1e9,)
import time; t0=time.time(); 
def slp(ws,pos,rad=1.5):
    r,A=lp(ws,pos); pen=lambda pos:None; f=r.fun if r.status==0 else 1e9; t=r.x if r.status==0 else np.ones(3)
    from scipy.optimize import NonlinearConstraint
    def obj(z): p=z[:6].reshape(3,2); return sum(z[6+k]*(TOT[ws[k]]-Dv(ws[k],np.hypot(pts[:,0]-p[k,0],pts[:,1]-p[k,1])).sum()) for k in range(3))/100
    def con(z): p=z[:6].reshape(3,2); d=sum(z[6+k]*Dv(ws[k],np.hypot(pts[:,0]-p[k,0],pts[:,1]-p[k,1])) for k in range(3)); return np.r_[d-1,2-d]
    s=minimize(obj,np.r_[pos,t],method='SLSQP',constraints=[{'type':'ineq','fun':con}],bounds=[(5,18),(6,15)]*3+[(0,1.8)]*3,options=dict(maxiter=150,ftol=1e-12)); return s.fun*100,s.x,con(s.x).min()
s0=np.array([14.5564,13.30811,16.35596,8.11816,8.72607,10.29346]); v,z,c=slp((0,0,1),s0); best=(v,z,c,(0,0,1)) if c>-1e-8 else best; print('from the incumbent',v,c)
while time.time()-t0<35:
    ws=tuple(sorted(rng.choice([0,0,0,1,1,1,2],3))); pos=rng.random(6)*np.array([13,9]*3)+np.array([5,6]*3); v,z,c=slp(ws,pos)
    if c>-1e-8 and v<best[0]-1e-7: best=(v,z,c,ws); print(ws,'%.7f'%v,'slack %.1e'%c)
print('best',best[0],best[3],best[1].tolist()); np.save('runs/dose_best_%s.npy'%sys.argv[1],np.r_[best[3],best[1]])
EOF
for q in 1 2; do perl -e 'alarm 60; exec @ARGV' .venv/bin/python dosepol.py $q 2>/dev/null | tail -3 & done; wait; cat runs/dose_all.log | cut -c1-120
