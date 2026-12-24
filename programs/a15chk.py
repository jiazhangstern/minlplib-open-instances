import sys; seed=int(sys.argv[1]); from a15bb import *
rng=np.random.default_rng(seed); t0=time.time(); n=0; bad=0; mg=1e9; near=1e9; dom=0; dm=1e9; e0=np.load('runs/a15_E.npy')
def orig(E,F_):   # full two-technology utility from the original data (years >=1), year 0 fixed
    KE=np.zeros((5,T)); KF=np.zeros((5,T)); KE[:,0]=K0; KF[:,0]=[P.lb[b*23] for b in FK]
    for t in range(1,T): KE[:,t]=.5*KE[:,t-1]+5*E[LD,t-1]; KF[:,t]=.5*KF[:,t-1]+5*F_[LD,t-1]
    a=1+5/(1+30*np.exp(-np.einsum('rtl,lt->rt',W,KE))); b=1+5/(1+30*np.exp(-np.einsum('rtl,lt->rt',W,KF))); return float((D*(E*a+F_*b)**.15*(Y-E-F_)**.85).sum())
E_=np.array([X[r*23:r*23+23] for r in range(11)]); Fl=np.array([X[(11+r)*23:(11+r)*23+23] for r in range(11)]); print('listed plan recomputed',orig(E_,Fl),'listed',-objective(P,X))
while time.time()-t0<45:
    # 1) dominance: any two-technology plan is no better than the single-technology plan with at least 15 percent
    for _ in range(20):
        u_=rng.random((11,T))*rng.choice([.2,.5,.95]); w_=rng.random((11,T))**rng.choice([.3,1,3]); E=np.maximum(Y*u_*w_,1e-4); F_=np.maximum(Y*u_*(1-w_),1e-4); E[:,0]=E_[:,0]; F_[:,0]=Fl[:,0]; one=np.maximum(E+F_,.15*Y); one[:,0]=E_[:,0]; v0=orig(E,F_); v1=J(one)[0]; dom+=v0>v1+1e-9; dm=min(dm,v1-v0)
    # 2) relaxation on a random box around a path
    s_=rng.choice([0.,.02,.1,.4]); p_=e0.copy(); y=Y[LD][:,1:22]; p_[np.ix_(LD,range(1,22))]=np.clip(e0[np.ix_(LD,range(1,22))]*(1+s_*rng.normal(size=(5,21))),.15*y,y-.011); v,z,K=J(p_); El,Eh,Kl,Kh=start(); w=rng.choice([.01,.1,.5,2.]); a=p_[np.ix_(LD,range(1,22))]; El=np.maximum(El,a-w*rng.random((5,21))*a); Eh=np.minimum(Eh,a+w*rng.random((5,21))*a); bx=prop((El,Eh,Kl,Kh)); assert (bx[2]<=K[:,1:]+1e-9).all() and (bx[3]>=K[:,1:]-1e-9).all(),'range lost the path'
    b=lp(bx,{})[0]; n+=1; bad+=v>b+1e-7; mg=min(mg,b-v)
    c1=[(r,t) for r in LD for t in range(1,22) if concave(W[r,t]@bx[2][:,t-1],W[r,t]@bx[3][:,t-1],bx[0][ix[r],t-1],bx[1][ix[r],t-1],Y[r,t])]
    for r,t in c1[:40]:   # midpoint concavity where claimed
        i=ix[r]; z1,z2=[W[r,t]@(bx[2][:,t-1]+(bx[3][:,t-1]-bx[2][:,t-1])*rng.random(5)) for _ in range(2)]; e1,e2=[bx[0][i,t-1]+(bx[1][i,t-1]-bx[0][i,t-1])*rng.random() for _ in range(2)]; near=min(near,g((z1+z2)/2)*h((e1+e2)/2,Y[r,t])-(g(z1)*h(e1,Y[r,t])+g(z2)*h(e2,Y[r,t]))/2)
print('seed',seed,'dominance failures',dom,'smallest gain %.2e'%dm,'| boxes',n,'bounds below the true value',bad,'smallest margin %.2e'%mg,'| midpoint concavity worst %.1e'%near)
