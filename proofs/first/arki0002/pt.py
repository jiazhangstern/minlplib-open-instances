"""python pt.py half seconds seed : better points for one half: six pieces drawn from the columns of the relaxation (runs/pr<half>.npz), local optimisation, then one or two pieces exchanged"""
exec(open('ark_cg.py').read().split("if __name__")[0]); import sys
h=int(sys.argv[1]); TL=float(sys.argv[2]); rng=np.random.default_rng(int(sys.argv[3])); e=H[h]['e']; t=H[h]['t']; i0,j0=e[:,0],20+e[:,1]; z=np.load('runs/pr%d.npz'%h); X=z['pts']; lo=np.tile(np.r_[np.zeros(20),-np.ones(20)],6); B=list(zip(lo,lo+1))
def g(x):
    x=x.reshape(6,40); s=np.tanh((x[:,i0]+x[:,j0])/2); r=s.sum(0)-t; d=r*(1-s*s); G=np.zeros((6,40))
    for k in range(6): G[k]=np.bincount(i0,d[k],40)+np.bincount(j0,d[k],40)
    return r@r,G.ravel()
from cnt import master
M=f(X[:,i0]+X[:,j0]).T; v,lam=master(M,t,[]); p=lam/lam.sum(); st=np.array([np.r_[tb[m[0]],tb[m[1]]] for m in H[h]['maps']]); bx=st.ravel(); b=b0=g(bx)[0]; print('half',h,'known point %.7f relaxation %.6f'%(b,v),flush=True); t0=time.time(); n=0; cur,cx=9.,None; hist=[]
while time.time()-t0<TL:
    n+=1; u=rng.random()
    if cx is None or u<.15: I=[rng.choice(len(p),6,p=p) for _ in range(300)]; q=[((M[:,a].sum(1)-t)**2).sum() for a in I]; x=X[I[int(np.argmin(q))]].copy(); new=True
    else:
        x=(bx if rng.random()<.5 else cx).reshape(6,40).copy(); new=False; k=rng.choice(6,rng.integers(1,3),replace=False); R=t-f(x[:,i0]+x[:,j0]).sum(0)
        for a in k: R+=f(x[a,i0]+x[a,j0])
        if len(k)==1: q=((M-R[:,None])**2).sum(0); x[k[0]]=X[rng.choice(np.argsort(q)[:40])]
        else:
            a=rng.choice(len(p),60,p=p); D=((M[:,a][:,:,None]+M[:,None,:]-R[:,None,None])**2).sum(0) if M.shape[1]<1500 else None; w=np.argsort(D.ravel())[:60]; w=rng.choice(w); x[k[0]]=X[a[w//M.shape[1]]]; x[k[1]]=X[w%M.shape[1]]
    r=so.minimize(g,x.ravel(),jac=True,method='L-BFGS-B',bounds=B,options=dict(maxiter=1500,maxfun=2000,ftol=1e-13,gtol=1e-9)); hist.append(r.fun)
    if r.fun<b-1e-9: b=r.fun; bx=r.x.copy(); np.save('runs/pt%d_%s.npy'%(h,sys.argv[3]),bx); print('better %.8f'%b,'after',n,'%.0fs'%(time.time()-t0),flush=True)
    if cx is None or r.fun<cur or new: cur,cx=r.fun,r.x.copy()
    else: 
        if rng.random()<np.exp((cur-r.fun)/.002): cur,cx=r.fun,r.x.copy()
print('END half',h,'best %.8f'%b,'start %.8f'%b0,'solves',n,'lowest results',np.round(np.sort(hist)[:6],6))
