"""60x40 topology models: root bound (numpy banded solves) and exact swap local search. python tls.py NAME bound|search SECONDS SEED"""
import sys,pickle,numpy as np,time,os; from scipy.linalg import solveh_banded
nm,mode,tl,seed=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]); d=pickle.load(open('work/%s.pkl'%nm,'rb')); E,n,bw,f=d['E'],d['n'],d['bw'],d['f']; V=1200; t0=time.time()
D=np.full((E,8),n); Kb=np.zeros((E,8,8))
for e in range(E): k=len(d['dof'][e]); D[e,:k]=d['dof'][e]; Kb[e,:k,:k]=d['K'][e]
I=np.repeat(D[:,:,None],8,2); J=np.repeat(D[:,None,:],8,1); m_=(I<n)&(J<n)&(I<=J); ab_i=(bw+I-J)[m_]; ab_j=J[m_]
def solve(b):
    v=(b[:,None,None]*Kb)[m_]; ab=np.bincount(ab_i*n+ab_j,v,minlength=(bw+1)*n).reshape(bw+1,n); u=solveh_banded(ab,f,check_finite=False,overwrite_ab=True); return np.r_[u,0.]
def en(u): ue=u[D]; return np.einsum('ei,eij,ej->e',ue,Kb,ue)
print(nm,'checker row types',{(len(r),tuple(sorted(r.values())),u) for r,u in d['chk'] if np.isfinite(u)},{(len(r),tuple(sorted(r.values()))) for r,u in d['chk'] if not np.isfinite(u)},flush=True)
if mode=='bound':
    b=np.full(E,.5); best=-1; it=0; hist=[]
    while time.time()-t0<tl:
        u=solve(b); q=en(u); c=f@u[:n]; S=np.sort(q)[::-1][:V].sum(); Dv=c*c/S; it+=1
        if Dv>best: best=Dv; ub=u*(c/S); bb=b.copy()
        if c-best<1e-6*c: break
        x=b*np.maximum(q,1e-14)**.5; lo,hi=0,1e6
        for _ in range(80):
            m=(lo+hi)/2; s=np.clip(x*m,1e-7,1).sum()
            if s>V: hi=m
            else: lo=m
        b=np.clip(x*lo,1e-7,1)
        if it%60==0: print('it',it,'relaxed c',c,'bound',best,'%.0fs'%(time.time()-t0),flush=True)
    print('ROOT',nm,'relaxed c',c,'dual bound',best,'its',it,'fractional',((b>.01)&(b<.99)).sum(),'%.0fs'%(time.time()-t0)); np.savez('work/%s_root.npz'%nm,b=bb,u=ub,bound=best)
else:
    rng=np.random.default_rng(seed); eps=1e-6; fn='work/%s_best_%d.npy'%(nm,seed); b=np.round(d['b0']).astype(int); rows=[[] for _ in range(E)]; R=[(np.array(list(r)),np.array(list(r.values())),u) for r,u in d['chk'] if np.isfinite(u)]; Rl=[(np.array(list(r)),np.array(list(r.values()))) for r,u in d['chk'] if not np.isfinite(u)]
    import re; from topo2 import ext      # lower bounds for the >= rows
    P=ext(nm)[0]; B={j:i for i,j in enumerate(P.int)}; C=[]
    for k in range(P.m):
        r={B[j]:c for j,c in P.J[k].items() if c and j in B}
        if r and len(r)<10 and not (P.con[k] and P.con[k][0]!='n') and all(j in B for j,c in P.J[k].items() if c): C.append((np.array(list(r)),np.array(list(r.values())),P.cl[k],P.cu[k]))
    for i,(a,v,l,h) in enumerate(C): [rows[e].append(i) for e in a]
    ok=lambda b,es:all(C[i][2]-1e-9<=C[i][1]@b[C[i][0]]<=C[i][3]+1e-9 for i in {i for e in es for i in rows[e]})
    assert ok(b,range(E)) and b.sum()<=V
    def full(b): K=np.zeros((n+1,n+1)); v=(np.where(b>0,1.,eps)[:,None,None]*Kb); np.add.at(K,(I,J),v); K=K[:n,:n]; G=np.zeros((n+1,n+1)); G[:n,:n]=np.linalg.inv(K); G[:n,:n]=(G[:n,:n]+G[:n,:n].T)/2; u=np.r_[G[:n,:n]@f,0.]; return G,u,f@u[:n]
    def delta(G,u,sets,sg):        # exact change for element groups, sets (m,k), sg +-1
        m,k=sets.shape; dd=D[sets].reshape(m,-1); K_=np.zeros((m,8*k,8*k)); 
        for a in range(k): K_[:,8*a:8*a+8,8*a:8*a+8]=Kb[sets[:,a]]*(sg[:,a]*(1-eps))[:,None,None]
        Gs=G[dd[:,:,None],dd[:,None,:]]; ue=u[dd]; X=np.linalg.solve(np.eye(8*k)+Gs@K_,ue[:,:,None]); return -np.einsum('mi,mij,mj->m',ue,K_,X[:,:,0])
    G,u,c=full(b); best=c; bb=b.copy(); print('start c(eps)',c,'sum',b.sum(),'%.0fs'%(time.time()-t0),flush=True); it=0; tabu=np.zeros(E,int); last=time.time()
    while time.time()-t0<tl:
        it+=1; al=np.arange(E)[:,None]; sg=np.where(b>0,-1.,1.)[:,None]; dl=delta(G,u,al,sg); s1=np.where(b>0)[0]; s0=np.where(b==0)[0]; s1=s1[tabu[s1]<=it]; s0=s0[tabu[s0]<=it]
        free=V-b.sum(); r1=s1[np.argsort(dl[s1])[:150]]; r0=s0[np.argsort(dl[s0])[:150]]
        if free>0: 
            for e in r0: 
                b[e]=1
                if ok(b,[e]): break
                b[e]=0
            G,u,c=full(b); 
            if c<best-1e-9: best=c; bb=b.copy(); np.save(fn,bb)
            continue
        pa=np.stack(np.meshgrid(r1,r0,indexing='ij'),-1).reshape(-1,2); ap=dl[pa].sum(1); pa=pa[np.argsort(ap)[:6000]]; dp=delta(G,u,pa,np.tile([-1.,1.],(len(pa),1))); o=np.argsort(dp); done=False; ch=[]; used=set(); tot=0.
        for k in o[:3000]:
            e,g=int(pa[k,0]),int(pa[k,1])
            if ch and dp[k]>-1e-6: break
            if e in used or g in used: continue
            b[e]=0;b[g]=1
            if ok(b,[e,g]): ch.append((e,g)); used|={e,g}; tot+=dp[k]
            else: b[e]=1;b[g]=0
            if ch and (dp[k]>-1e-6 or len(ch)>=8): break
        if not ch: break
        G2,u2,c2=full(b)
        if len(ch)>1 and c2>c+dp[o[0]]*.5:       # interaction: keep only the first swap
            for e,g in ch[1:]: b[e]=1;b[g]=0
            if not ok(b,[x for y in ch for x in y]): 
                for e,g in ch[1:]: b[e]=0;b[g]=1
            else: ch=ch[:1]; G2,u2,c2=full(b)
        up=c2>c-1e-9; G,u,c=G2,u2,c2
        if up:
            for e,g in ch: tabu[e]=it+int(rng.integers(8,30)); tabu[g]=it+int(rng.integers(8,30))
        if c<best-1e-9: best=c; bb=b.copy(); np.save(fn,bb)
        if time.time()-last>15: last=time.time(); print('it',it,'c',c,'best',best,'%.0fs'%(time.time()-t0),flush=True)
    print('SEARCH',nm,'best c(eps)',best,'its',it,flush=True)
