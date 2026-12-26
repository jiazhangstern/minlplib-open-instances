"""opt.py NAME M.npy OUT.npz SECONDS [START.npz]: maximises the bound of tb.py (L-BFGS on a smoothed function, temperature lowered in steps); prints the exact bound of the current multipliers"""
from tb import *
import sys,time,pickle; from scipy.optimize import minimize
nm,mf,out,tl=sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]); M=sym8(np.load(mf)); t0=time.time(); nact=0
def pack(y,lam,mu,eta,z): return np.concatenate([y/.05,[lam/1e-3],mu.ravel()/.01,eta/2e-3,z/.05])
def make(o):
    nE=5*E; a=nE+1; b=a+20*o.np; c=b+4*o.np
    def un(x): 
        v=o.GG.solve(o.G@(x[:nE]*.05)); return v,x[nE]*1e-3,o.cen(x[a:b].reshape(-1,5)*.01),o.cen(x[b:c]*2e-3),o.proj(x[c:]*.05)
    def fun(x,T):
        val,gv,gl,gmu,geta,gf,_=o.bound(*un(x),T); return -val,-np.concatenate([o.G.T@o.GG.solve(gv)*.05,[gl*1e-3],o.cen(gmu).ravel()*.01,o.cen(geta)*2e-3,o.proj0(gf)*.05])
    return un,fun
if __name__=='__main__':
    mir='mbb' in nm; o=Prob(nm,M*0,mir); 
    if len(sys.argv)>5: x=np.load(sys.argv[5])['x']; S=[1.]
    else:
        d=pickle.load(open('../w/work/%s.pkl'%nm,'rb')); z=np.load('../w/work/%s_root.npz'%nm); u=np.zeros(o.n); u[d['perm']]=z['u'][:o.n]; u*=np.sign(o.F@u); en=((o.G.T@u).reshape(E,5)**2/o.Kp).sum(1); lam=np.sort(en)[::-1][int(o.V)]; fs=o.proj(np.repeat(z['b'],5)*(np.tile(1/o.Kp,E)*(o.G.T@u))); x=pack(o.G.T@u,lam,np.zeros((4*o.np,5)),np.zeros(4*o.np),fs); S=[.25,.5,.75,1.]
    best=-9
    for s in S:
        o=Prob(nm,M*s,mir); un,fun=make(o)
        for T,it in ([(1e-3,150),(2e-4,150)] if s<1 else [(1e-3,300),(3e-4,400),(1e-4,600),(3e-5,900),(1e-5,1500),(3e-6,3000),(1e-6,6000)]):
            for rep in range(1 if s<1 else 4):
                if time.time()-t0>tl: break
                r=minimize(fun,x,args=(T,),jac=True,method='L-BFGS-B',options=dict(maxiter=it//(1 if s<1 else 4),maxcor=30,maxfun=10**6,ftol=1e-13,gtol=1e-9)); x=r.x
                ex=o.bound(*un(x))[0]; print('scale %.2f T %.0e its %d smoothed %.6f bound %.6f  %.0fs'%(s,T,r.nit,-r.fun,ex,time.time()-t0),flush=True)
                if s==1 and ex>best: best=ex; np.savez(out,x=x,best=best)
    print('best bound',best)
