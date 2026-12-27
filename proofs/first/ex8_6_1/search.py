"""python search.py lj|morse N L M R rounds out.txt [bad.txt]: search for a three-point certificate (floating point; the proof is prove.cpp).
E = sum_pairs V.  For every atom i, l=0..L and psd F_l:  sum_{j,k != i} phi_l(r_ij)'F_l phi_l(r_ik) P_l(cos jik) >= 0 (j=k included); for a_s>=0: sum_{j,k} exp(-|x_j-x_k|^2/(2 s^2)) >= 0 (j=k included).
t=exp(-(r/R)^2); phi_0=(T_0..T_{M-1})(2t-1), phi_l = t*(T_0..T_{M-2})(2t-1) for l>=1.  All these sums together are sum over triples of G(T); if sum V(sides)/(N-2)-G(T)>=c for all triangles, E>=c*N(N-1)(N-2)/6."""
import sys,time,os,numpy as np,clarabel,scipy.sparse as sp
kind,N,L,M,R,RO,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6]),sys.argv[7]; NT=N*(N-1)*(N-2)/6; R2=2**.5
V=(lambda r:np.maximum(r,1e-9)**-12-2*np.maximum(r,1e-9)**-6) if kind=='lj' else (lambda r:(1-np.exp(3-3*r))**2-1)
rmin=.4 if kind=='lj' else 0.; SG=np.array([.25,.375,.5,.625,.75,1.,1.25,1.5]); sz=[M]+[M-1]*L; TR=[np.triu_indices(q) for q in sz]; k0=1+len(SG); off=k0+np.cumsum([0]+[q*(q+1)//2 for q in sz]); n=off[-1]
def phi(r): t=np.exp(-(r/R)**2); C=np.polynomial.chebyshev.chebvander(2*t-1,M-1); return C,t[:,None]*C[:,:M-1]
def rows(T):
    A=np.zeros((len(T),n)); A[:,0]=1; P=[phi(T[:,k]) for k in range(3)]; g=lambda r:np.exp(-r[:,None]**2/(2*SG**2)); A[:,1:k0]=2/(N-2)*sum(g(T[:,k]) for k in range(3))+N/NT
    for x,y,z in ((0,1,2),(0,2,1),(1,2,0)):
        X,Y,Z=T[:,x],T[:,y],T[:,z]; Q=np.polynomial.legendre.legvander(np.clip((X*X+Y*Y-Z*Z)/np.maximum(2*X*Y,1e-12),-1,1),L)
        for l in range(L+1): I,J=TR[l]; f,h=P[x][l>0],P[y][l>0]; A[:,off[l]:off[l+1]]+=Q[:,l,None]*(f[:,I]*h[:,J]+f[:,J]*h[:,I])*np.where(I==J,1.,R2)
    for l in range(L+1): I,J=TR[l]; A[:,off[l]:off[l+1]]+=sum(P[k][l>0][:,I]*P[k][l>0][:,J] for k in range(3))*np.where(I==J,1.,R2)*2/(N-2)
    return A,V(T).sum(1)/(N-2)
def small():       # three nearly equal points: the same inequality with every P_l replaced by 1 (used by the proof for tiny triangles), with room MARG
    r=np.array([0,.02,.04,.06]); A=np.zeros((len(r),n)); A[:,0]=1; P=phi(r); A[:,1:k0]=6/(N-2)*np.exp(-r[:,None]**2/(2*SG**2))+N/NT
    for l in range(L+1): I,J=TR[l]; A[:,off[l]:off[l+1]]=P[l>0][:,I]*P[l>0][:,J]*np.where(I==J,1.,R2)*(6+6/(N-2))
    return A,3*V(np.full(4,.06))/(N-2)-MARG
MARG=2.
def solve(T,tr=1e-7):
    A,b=rows(T)
    if kind!='lj': A1,b1=small(); A=np.vstack([A,A1]); b=np.r_[b,b1]
    k=k0-1; T=A      # only its length is used below
    sc=1/np.maximum(1,abs(b)); A=A*sc[:,None]; b=b*sc; q=np.zeros(n); q[0]=-1
    for l in range(L+1): I,J=TR[l]; q[off[l]:off[l+1]]+=tr*(I==J)
    B=[sp.csc_matrix(A),-sp.eye(k,n,k=1).tocsc()]
    for l in range(L+1): I,J=TR[l]; o=np.lexsort((I,J)); B.append(sp.csc_matrix((-np.ones(len(o)),(np.arange(len(o)),off[l]+o)),shape=(len(o),n)))
    G=sp.vstack(B).tocsc(); s=clarabel.DefaultSettings(); s.verbose=False; s.max_threads=1; r=clarabel.DefaultSolver(sp.csc_matrix((n,n)),q,G,np.r_[b,np.zeros(n-1)],[clarabel.NonnegativeConeT(len(T)+k)]+[clarabel.PSDTriangleConeT(z) for z in sz],s).solve(); return np.array(r.x),str(r.status)
def exact(x):       # factors: F_l = H_l H_l' with doubles, and the vector that belongs to them
    H=[]; y=x.copy(); y[1:k0]=np.maximum(y[1:k0],0)
    for l in range(L+1):
        I,J=TR[l]; F=np.zeros((sz[l],)*2); a=x[off[l]:off[l+1]]/np.where(I==J,1.,R2); F[I,J]=a; F[J,I]=a; w,U=np.linalg.eigh(F); i=w>1e-9*max(1,w.max()); h=U[:,i]*w[i]**.5; H.append(h); F=h@h.T; y[off[l]:off[l+1]]=F[I,J]*np.where(I==J,1.,R2)
    return y,H
sl=lambda x,T:(lambda A,b:b-A@x)(*rows(T))
def tri(r): r=np.sort(np.maximum(abs(r),rmin),1); z=r[:,2]>r[:,0]+r[:,1]; r[z,2]=(r[:,0]+r[:,1])[z]; return r
def scan(x,seed,q=300000):
    g=np.random.default_rng(seed); hi=np.where(g.random((q,1))<.6,2.7,7.); hi=np.where(g.random((q,1))<.2,.7,hi); T=tri(rmin+(hi-rmin)*g.random((q,3))); v=sl(x,T); i=np.argsort(v)[:6000]; _,j=np.unique(np.floor(T[i]/.1).astype(int),axis=0,return_index=True); i=i[np.sort(j)][:500]; p=T[i]; v=v[i]; h=.05
    for _ in range(12):
        C=tri((p[:,None]+h*g.normal(size=(len(p),24,3))).reshape(-1,3)); w=sl(x,C).reshape(len(p),24); k=w.argmin(1); b=w.min(1)<v; p[b]=C.reshape(len(p),24,3)[np.arange(len(p)),k][b]; v=np.minimum(v,w.min(1)); h*=.65
    return p,v
if __name__=='__main__':
    SD=int(os.environ.get("SEED","0")); t0=time.time(); g=np.random.default_rng(SD); T=np.vstack([tri(rmin+(5-rmin)*g.random((3000,3))),tri(rmin+(2.5-rmin)*g.random((3000,3))),[[1,1,1.],[1,1,2],[8,8,8],[1,8,8],[1,9,10],[20,20,20],[1,20,20]],np.c_[np.linspace(rmin,4,60),np.full((60,2),20.)]])
    if len(sys.argv)>8: T=np.vstack([T,tri(np.loadtxt(sys.argv[8],ndmin=2))])
    best=-9e9
    for r in range(RO):
        x,st=solve(T); y,H=exact(x); p,v=scan(y,r+1+1000*SD); vT=sl(y,T); mn=min(v.min(),vT.min(),0); c=y[0]+mn; print('round',r,st,'rows',len(T),'relaxed %.5f'%(x[0]*NT),'worst %.1e'%mn,'corrected %.5f'%(c*NT),'ranks',[h.shape[1] for h in H],'norm %.1e'%max(abs(h).max() for h in H),'%.0fs'%(time.time()-t0),flush=True)
        if c>best:
            best=c
            with open(out,'w') as f:
                f.write('%s %d %d %d %r %d\n'%(kind,N,L,M,R,len(SG))+'%r\n'%float(c)+' '.join('%r %r'%(float(a),float(b)) for a,b in zip(SG,y[1:k0]))+'\n')
                for h in H: f.write('%d %d\n'%h.shape+' '.join(repr(float(q)) for q in h.ravel())+'\n')
        if mn>-3e-6: break
        T=np.vstack([T[vT<.3*np.maximum(1,abs(V(T).sum(1)))],p[v<.01]])
