"""column generation per half: distance from target to 6*conv(Pi); oracle by local search (estimate only)"""
exec(open('ark0.py').read()); import scipy.optimize as so, clarabel, time
f=lambda z:np.tanh(z/2)
H=[]
for h in (0,1):
    c=6*h; ks=np.array([k for k in range(152) if lb[E_[K[k][0],0]] //6==h]) if False else np.array([k for k in range(152) if any(lb[E_[e,0]]==c for e in K[k])])
    pc=[np.where(lb==q)[0] for q in range(c,c+6)]; 
    # canonical labels: match copies through outputs
    base={}; ed=[]
    pidx={}; 
    for q in range(c,c+6):
        for k_i,k in enumerate(ks):
            e=[e for e in K[k] if lb[E_[e,0]]==q][0]; base.setdefault(q,[]).append(E_[e])
    B0=np.array(base[c]); P0=sorted(set(B0[:,0])); N0=sorted(set(B0[:,1])); e0=np.array([[P0.index(a),N0.index(b)] for a,b in B0]); maps=[]
    for q in range(c,c+6):
        Bq=np.array(base[q]); mp_=np.full((2,20),-1)
        for (a,b),(i,j) in zip(Bq,e0): assert mp_[0,i] in (-1,a) and mp_[1,j] in (-1,b); mp_[0,i]=a; mp_[1,j]=b
        maps.append(mp_)
    H.append(dict(ks=ks,e=e0,maps=maps,t=tg[ks]))
if __name__=='__main__':
    print('same graph in both halves',(H[0]['e']==H[1]['e']).all(),'targets equal',(H[0]['t']==H[1]['t']).mean())
    for h in H:
        e=h['e']; t=h['t']; PN=np.array([np.r_[tb[m[0]],tb[m[1]]] for m in h['maps']]); print('half value',((sum(f(x[e[:,0]]+x[20+e[:,1]]) for x in PN)-t)**2).sum()); print(np.round(PN[:, :20],2)); print(np.round(PN[:,20:],2))
        lo=np.r_[np.zeros(20),-np.ones(20)]; hi=lo+1; rng=np.random.default_rng(0); cols=[f(x[e[:,0]]+x[20+e[:,1]]) for x in PN]; t0=time.time()
        def orc(w,starts):
            def g(x): s_=f(x[e[:,0]]+x[20+e[:,1]]); q=w*.5*(1-s_**2); return w@s_,np.bincount(e[:,0],q,40)+np.bincount(20+e[:,1],q,40)
            R=[]
            for s0 in starts: r=so.minimize(g,s0,jac=True,method='L-BFGS-B',bounds=list(zip(lo,hi))); R.append((r.fun,r.x))
            R.sort(key=lambda r:r[0]); return R
        best=-9; pts=list(PN)
        while time.time()-t0<25:
            M=np.array(cols).T; m=M.shape[1]; st=clarabel.DefaultSettings(); st.verbose=False
            r=clarabel.DefaultSolver(sp.triu(sp.csc_matrix(2*M.T@M+1e-12*np.eye(m)),format='csc'),-2*M.T@t,sp.csc_matrix(np.vstack([np.ones((1,m)),-np.eye(m)])),np.r_[6.,np.zeros(m)],[clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(m)],st).solve(); lam=np.array(r.x); y=M@lam; v=((y-t)**2).sum(); w=2*(y-t)
            R=orc(w,[rng.uniform(lo,hi) for _ in range(12)]+[pts[i] for i in np.argsort(-lam)[:8]]); base=min(w@c for c in cols); gap=6*(base-R[0][0]); best=max(best,v-gap)
            seen=set()
            for a,x in R:
                if a<base-1e-7 and round(a,6) not in seen: seen.add(round(a,6)); cols.append(f(x[e[:,0]]+x[20+e[:,1]])); pts.append(x)
            if gap<1e-6: break
        print('mix value',v,'estimate of bound',best,'cols',len(cols),'gap',gap,'support',(lam>1e-4).sum(),np.round(np.sort(lam)[::-1][:12],2)); h['w']=w
    np.savez('runs/ark_w.npz',w0=H[0]['w'],w1=H[1]['w'])
