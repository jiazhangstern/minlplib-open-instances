from infjet import *
l,u=L[reps],U[reps]; Xs=np.clip(X[reps],l,u); c2={10,21,39,41,49,51,59}; mem=[set(np.nonzero(Nb[:,k])[0]) for k in range(nz)]; mix=[k for k in range(nz) if mem[k]&c2 and mem[k]-c2]; D1=[k for k in range(nz) if not mem[k]&c2]; D2=[k for k in range(nz) if mem[k]&c2]
print('directions: category 1',len(D1),'category 2',len(D2),'mixed ties',len(mix)); T_=Nb.T@np.array(F(X[:64])[2])@Nb; print('cross block',np.abs(T_[np.ix_(D1,D2)]).max()); ALL=list(ST); S1=[s for s in ALL if not set(s[0])&c2]; S2=[s for s in ALL if set(s[0])<=c2]; print('stores',len(S1),len(S2))
def cert(D,S,z,lo,hi,verbose=False):
    import infjet; ST[:]=S; Bx_.lo=np.minimum(lo-z,0); Bx_.hi=np.maximum(hi-z,0); o=[k for k in range(nz) if k not in D]; Bx_.lo[o]=0; Bx_.hi[o]=0; h=-hess(z); n=len(D); D=np.array(D); h=Jt(h.v[np.ix_(D,D)],h.g[np.ix_(D,D)],h.r[np.ix_(D,D)]); i=np.arange(n); dg=h.ix(i,i)
    try: s_=jpow(dg,-.5)
    except AssertionError: 
        if verbose: print('  diagonal reaches zero: linear %.3f remainder %.3f'%((Ls(dg.g)/dg.v).max(),(dg.r/dg.v).max()))
        return -9.
    br=lambda a,ax: Jt(np.broadcast_to(np.expand_dims(a.v,ax),(n,n)),np.broadcast_to(np.expand_dims(a.g,ax),(n,n,nz)),np.broadcast_to(np.expand_dims(a.r,ax),(n,n))); G=h*br(s_,1)*br(s_,0); G.g[i,i]=0; G.r[i,i]=0
    lam=np.linalg.eigvalsh((G.v+G.v.T)/2)[0]; r1=np.linalg.norm(np.maximum(Ls(G.g),Ls(G.g).T),2); r2=np.linalg.norm(np.maximum(G.r,G.r.T),2); k1=(Ls(dg.g)/dg.v).max(); k2=(dg.r/dg.v).max(); S=np.linspace(0,1,2001); t=lam-S*r1-S**2*r2; wt=np.where(t>0,np.maximum(1-S*k1-S**2*k2,0),1+S*k1+S**2*k2); v=np.trapezoid(2*(1-S)*t*wt,S)
    if verbose: print('  eigenvalue %.3f first-order %.3f remainder %.3f diagonal change %.3f+%.3f -> test %.3f'%(lam,r1,r2,k1,k2,v))
    return v
if __name__=='__main__':
    for nm,D,S in (('category 1',D1,S1),('category 2',D2,S2)):
        for sh in (1.,.7,.5,.35): print(nm,'scale',sh); cert(D,S,Xs,Xs+(l-Xs)*sh,Xs+(u-Xs)*sh,True)
    print('cat 2 half-widths relative',[(reps[k],round(float((u[k]-l[k])/Xs[k]),3)) for k in D2],'prices',np.round(Xs[D2],3))
