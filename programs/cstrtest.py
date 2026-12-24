"""Try to break the series-optimality claim: random and locally optimised 5-tank networks with full recycle, solved from the balances themselves (not from the DP)."""
import json; from cstr import *; from scipy.optimize import minimize
rng=np.random.default_rng(3)
def net(par,a0,k1,k2,K):      # par: feed split(5), routing logits 5x6 (last = product), log volumes
    g=np.exp(par[:5]); g/=g.sum(); W=np.exp(par[5:35].reshape(5,6)); W/=W.sum(1,keepdims=True); V=np.exp(par[35:40]); F=np.linalg.solve(np.eye(5)-W[:,:5].T,g); T=(W[:,:5]*F[:,None]).T   # T[j,i] flow i->j
    a=np.full(5,.3*a0)
    for _ in range(200):       # Newton on F a - T a - g a0 + V(k1 a+K a^2)=0
        r=F*a-T@a-g*a0+V*(k1*a+K*a*a); J=np.diag(F+V*(k1+2*K*a))-T; d=np.linalg.solve(J,r); a=a-d
        if abs(d).max()<1e-14: break
    b=np.linalg.solve(np.diag(F+V*k2)-T,V*k1*a); p=W[:,5]*F; return p@b/p.sum(),a.min(),abs(r).max()
for nm in ('ex8_3_2','ex8_3_4','ex8_3_5'):
    P,a0,k1,k2,K,k3=parse(nm); ub=-json.load(open('results/%s.json'%nm))['new_dual']; m=0
    for t in range(4000):
        q=np.r_[rng.normal(size=5)*3,rng.normal(size=30)*rng.choice([1,3,6]),rng.normal(size=5)*2-2]; v,am,r=net(q,a0,k1,k2,K); m=max(m,v if am>0 else 0); assert am<=0 or v<=ub,(v,ub)
    loc=[]
    for t in range(6):
        q=np.r_[rng.normal(size=5),rng.normal(size=30)*2,rng.normal(size=5)-2]; z=minimize(lambda q:-net(np.clip(q,-25,25),a0,k1,k2,K)[0],q,method='L-BFGS-B',options=dict(maxiter=400,maxfun=40000)); loc.append(-z.fun)
    print(nm,'bound',ub,'random best',m,'optimised recycle networks',np.round(sorted(loc)[-3:],7),'exceed',max(loc)>ub,flush=True)
