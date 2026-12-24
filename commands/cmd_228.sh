# recorded: parabol_p
cd . && cat > rec_par.py <<'EOF'
from ledger import *; from show import *; import json,os
lb=json.load(open('live_bounds.json')) if os.path.exists('live_bounds.json') else {}
def best(nm): P=read(nm); X=min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)); return P,X,objective(P,X)
P,X,o=best('parabol_p'); assert violation(P,X)<1e-8
rec('parabol_p',2.316130138938863,'numeric','Heat equation eliminated exactly to 192 boundary states. State ranges proved step by step by LPs with dual-checked bounds; the second root of the boundary quadratic excluded before the last step and treated as its own case there. Branch and bound (199+3 boxes) over 8 concave directions, each node a full Lagrangian dual whose value is recomputed from the multipliers (parabrng.py, parabn.py, checks in parabchk.py). Double precision, not interval arithmetic.',primal=o,x=X,optimal=True)
hw='SDP relaxation (W=vv^H, one block per network copy) with branch and bound on the install binaries; dual value recomputed after projection onto the dual cone, leftover residual charged with every lifted quantity assumed at most 10 per unit (largest seen about 3) (capsdp.py)'
for nm,b in (('deb10',198.50763696808093),('var_con5',273.74518576770487),('var_con10',440.46152834474884)):
    P,X,o=best(nm); assert b<o; rec(nm,b,'numeric',hw,primal=o,x=X); print(nm,b,o,'rel gap %.2e'%((o-b)/abs(o)),'best live',{k:v for k,v in (lb.get(nm) or {}).items()} if isinstance(lb.get(nm),dict) else lb.get(nm))
EOF
.venv/bin/python rec_par.py | cut -c1-300; .venv/bin/python - <<'EOF'
s=open('./wnolag.py').read(); i=s.index("    pool=mp.get_context('fork')")
s=s[:i]+'''    pool=mp.get_context('fork').Pool(NW,init,(nm,)); t0=time.time(); TT=float(sys.argv[4]); import json; from cvxopt import matrix,solvers; solvers.options['show_progress']=False
    # cuts per period: value = base + g.y for y=(lam,mu); base = cost of the feasible period point, g its price gradient
    nY=D_.nl+1; cuts=[[] for _ in range(D_.T)]
    def grad(t,x):
        g=np.zeros(nY)
        for i,(tt,a,b) in enumerate(D_.link):
            if tt==t: g[i]+=x[a]
            if tt+1==t: g[i]-=x[b]
        g[-1]=-x[D_.sumv[t]]; return sum(float(D_.og.get(j,0))*x[j] for j in x),g
    for t in range(D_.T): cuts[t].append(grad(t,{j:D_.X[j] for j in D_.big[t]}))
    def ev(y):
        tot=y[-1]*D_.need; bs=np.zeros(D_.T); mx=0
        for t,b,x,st,sec in pool.imap_unordered(sub,[(t,D_.coef(t,y[:-1],y[-1]),TLs,2e-5) for t in range(D_.T)]):
            bs[t]=b; tot+=b; mx=max(mx,sec)
            if x is not None: cuts[t].append(grad(t,x))
        return tot,bs,mx
    y=np.r_[lam,mu]; fn='runs/wnolag_%s.npz'%nm; import os
    if os.path.exists(fn): y=np.load(fn)['y']
    best,bs,mx=ev(y); yb=y.copy(); w=1.; it=0; sc=np.r_[np.full(D_.nl,1.),4.]; print('start bound',best,'slowest period %.1fs'%mx,flush=True); np.savez(fn,y=yb,b=best,bs=bs)
    while time.time()-t0<TT:
        # proximal bundle master: max mu*need + sum theta_t - (1/2w) |(y-yb)/sc|^2
        nv=nY+D_.T; Q=np.zeros((nv,nv)); Q[range(nY),range(nY)]=1/(w*sc**2); q=np.zeros(nv); q[:nY]=-yb/(w*sc**2); q[nY-1]-=D_.need; q[nY:]=-1; G=[];h=[]
        for t in range(D_.T):
            for a,g in cuts[t]: r=np.zeros(nv); r[:nY]=-g; r[nY+t]=1; G.append(r); h.append(a)
        r=np.zeros(nv); r[nY-1]=-1; G.append(r); h.append(0.); z=np.array(solvers.qp(matrix(Q),matrix(q),matrix(np.array(G)),matrix(np.array(h)))['x']).ravel(); yn=z[:nY]; yn[-1]=max(yn[-1],0); mod=yn[-1]*D_.need+z[nY:].sum(); it+=1
        if mod-best<2e-5*D_.UB: print('prices optimal: model value',mod); break
        v,b2,mx=ev(yn); ok=v>=best+.1*(mod-best)
        if v>best: best=v; yb=yn.copy(); bs=b2; np.savez(fn,y=yb,b=best,bs=bs)
        w=w*2 if ok else max(w*.5,1e-2); print('  it',it,'value %.4f best %.4f model %.4f'%(v,best,mod),'step',round(w,3),'slowest %.1fs'%mx,'%.0fs'%(time.time()-t0),flush=True)
    print('FINAL',nm,'bound',best,'UB',D_.UB,'%.0fs'%(time.time()-t0))
'''; open('./wnolag.py','w').write(s)
EOF
(nohup .venv/bin/python -u wnolag.py waterno2_06 4 60 1200 > runs/wnolag_06.log 2>&1 &); sleep 45; tail -4 runs/wnolag_06.log
