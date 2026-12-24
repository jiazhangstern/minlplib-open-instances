"""SDP lower bound for single-row layout (faclayN): Z=yy^T over ordering variables, 3-cycle equations, triangle + LS cuts, ADMM.
safe bound from any multipliers: b'y - sum(lam) + N*min(0,lmin(C-A*y-B*lam)).  python sdpf.py n SECONDS [resume]"""
import sys,time,os,numpy as np,numba as nb; sys.path.insert(0,'work'); from fls import rd,between
@nb.njit(cache=True)
def setup(n,l,c,idx):
    N=n*(n-1)//2; C=np.zeros((N,N)); K=0.
    for k in range(n):
        for i in range(n):
            if i==k: continue
            for j in range(i+1,n):
                if j==k: continue
                a=idx[k,i]; b=idx[k,j]; s=(1. if k<i else -1.)*(1. if k<j else -1.); w=c[i,j]*l[k]/2; K+=w; C[a,b]-=w*s/2; C[b,a]-=w*s/2
    return C,K
@nb.njit(cache=True)
def trip(n,idx):
    m=n*(n-1)*(n-2)//6; T=np.zeros((m,3),np.int64); t=0
    for i in range(n):
        for j in range(i+1,n):
            for k in range(j+1,n): T[t,0]=idx[i,j]; T[t,1]=idx[i,k]; T[t,2]=idx[j,k]; t+=1
    return T
@nb.njit(cache=True,parallel=True)
def A3(Z,T):
    r=np.empty(len(T))
    for t in nb.prange(len(T)): a,b,c=T[t]; r[t]=Z[a,c]-Z[a,b]-Z[b,c]
    return r
@nb.njit(cache=True,parallel=True)
def addA3(M,T,y,s):           # M += s*A3^*(y)   (entries disjoint)
    for t in nb.prange(len(T)):
        a,b,c=T[t]; v=s*y[t]/2; M[a,c]+=v; M[c,a]+=v; M[a,b]-=v; M[b,a]-=v; M[b,c]-=v; M[c,b]-=v
@nb.njit(cache=True,parallel=True)
def Bz(Z,E,sg):
    r=np.empty(len(E))
    for t in nb.prange(len(E)): r[t]=sg[t,0]*Z[E[t,0],E[t,1]]+sg[t,1]*Z[E[t,2],E[t,3]]+sg[t,2]*Z[E[t,4],E[t,5]]
    return r
@nb.njit(cache=True)
def addB(M,E,sg,lam,s):
    for t in range(len(E)):
        if lam[t]==0: continue
        for u in range(3): a=E[t,2*u]; b=E[t,2*u+1]; v=s*lam[t]*sg[t,u]/2; M[a,b]+=v; M[b,a]+=v
@nb.njit(cache=True)
def colw(N,E):
    cnt=np.zeros((N,N)); 
    for t in range(len(E)):
        for u in range(3): a=E[t,2*u]; b=E[t,2*u+1]; cnt[a,b]+=1; cnt[b,a]+=1
    d=np.empty(len(E))
    for t in range(len(E)): d[t]=.5*(cnt[E[t,0],E[t,1]]+cnt[E[t,2],E[t,3]]+cnt[E[t,4],E[t,5]])
    return d
SG=np.array([[1.,1.,1.],[1.,-1.,-1.],[-1.,1.,-1.],[-1.,-1.,1.]])
@nb.njit(cache=True,parallel=True)
def septri(Z,thr,cap,SG):       # sg.Z >= -1 for each triple
    N=len(Z); out=[np.zeros((0,4)) for _ in range(N)]
    for a in nb.prange(N):
        buf=np.empty((cap,4)); k=0
        for b in range(a+1,N):
            zab=Z[a,b]
            for c in range(b+1,N):
                x=zab; y=Z[a,c]; w=Z[b,c]
                m=x+y+w; q=0
                v=x-y-w
                if v<m: m=v; q=1
                v=-x+y-w
                if v<m: m=v; q=2
                v=-x-y+w
                if v<m: m=v; q=3
                if m<-1-thr and k<cap: buf[k,0]=m; buf[k,1]=a*N+b; buf[k,2]=c; buf[k,3]=q; k+=1
        out[a]=buf[:k].copy()
    return out
@nb.njit(cache=True,parallel=True)
def sepls(Z,T,thr,cap):     # -1 <= Z[ij,m]+Z[jk,m]-Z[ik,m] <= 1
    N=len(Z); out=[np.zeros((0,4)) for _ in range(len(T))]
    for t in nb.prange(len(T)):
        a,b,c=T[t]; buf=np.empty((cap,4)); k=0
        for m in range(N):
            v=Z[a,m]+Z[c,m]-Z[b,m]
            if abs(v)>1+thr and k<cap and m!=a and m!=b and m!=c: buf[k,0]=-abs(v); buf[k,1]=t; buf[k,2]=m; buf[k,3]=-np.sign(v); k+=1
        out[t]=buf[:k].copy()
    return out
def main(n,tl,resume,maxc=60000):
    t0=time.time(); k,l,c=rd(n); idx=np.zeros((n,n),np.int64); N=0
    for i in range(n):
        for j in range(i+1,n): idx[i,j]=idx[j,i]=N; N+=1
    C,K=setup(n,l,c,idx); half=sum(c[i,j]*(l[i]+l[j])/2 for i in range(n) for j in range(i+1,n)); T=trip(n,idx)
    rng=np.random.default_rng(0)
    for _ in range(5):          # check of the reformulation on random orders
        p=rng.permutation(n); pos=np.argsort(p); y=np.zeros(N)
        for i in range(n):
            for j in range(i+1,n): y[idx[i,j]]=1. if pos[i]<pos[j] else -1.
        assert abs(K+y@C@y-between(p,l,c))<1e-6*K; assert abs(A3(np.outer(y,y),T)+1).max()<1e-12
    import glob
    ub=min(between(np.load(f),l,c) for f in glob.glob('work/fac_%d_*.npy'%n)); sc=np.linalg.norm(C)/N; C0=C/sc; b3=-1.; print('n',n,'N',N,'UB centre',ub+half,'setup %.0fs'%(time.time()-t0),flush=True)
    E=np.zeros((0,6),np.int64); sg=np.zeros((0,3)); lam=np.zeros(0); fn='work/sdp_%d.npz'%n
    Z=np.eye(N); S=np.zeros((N,N)); yd=np.zeros(N); y3=np.zeros(len(T)); sig=1.; best=-1e18; keys=set()
    if resume and os.path.exists(fn): d=np.load(fn); Z,S,yd,y3,sig,best,E,sg,lam=d['Z'].astype(float),d['S'].astype(float),d['yd'],d['y3'],float(d['sig']),float(d['best']),d['E'],d['sg'],d['lam']; print('resumed, best',best,'cuts',len(E),flush=True)
    dB=colw(N,E) if len(E) else np.zeros(0); it=0; rnd=0; lastL=1; inner=60 if not len(E) else 40; last=time.time()
    while True:
        for q in range(inner):
            # y step (A A* diagonal: diag 1, 3-cycles 3/2)
            M=C0-S; 
            if len(E): addB(M,E,sg,lam,-1.)
            yd=np.diag(M)+(1-np.diag(Z))/sig; y3=(A3(M,T)+(b3-A3(Z,T))/sig)/1.5
            R=C0.copy(); R[np.diag_indices(N)]-=yd; addA3(R,T,y3,-1.)      # C - A*y
            if len(E):
                G=R-S; addB(G,E,sg,lam,-1.)          # current slack mismatch
                g=Bz(G,E,sg)+(-1.-Bz(Z,E,sg))/sig; lam=np.maximum(0,lam+g/dB); addB(R,E,sg,lam,-1.)
            W=R-Z/sig; w,V=np.linalg.eigh(W); neg=w<0; kneg=int(neg.sum())
            if kneg<N-kneg: X=V[:,neg]*np.sqrt(-w[neg]); Zm=X@X.T; S=W+Zm
            else: X=V[:,~neg]*np.sqrt(w[~neg]); S=X@X.T; Zm=S-W
            Zn=sig*Zm; dZ=Zn-Z; Z=Z+1.6*dZ if not len(E) else Z+1.4*dZ; it+=1
            rp=np.sqrt(((np.diag(Z)-1)**2).sum()+((A3(Z,T)+1)**2).sum())/N; rd_=np.linalg.norm(dZ)/sig/N
            if q%10==9: sig=min(1e4,max(1e-4,sig*(1.15 if rp*1.0<rd_/np.linalg.norm(C0)*N else 1/1.15)))
        # safe bound
        M=C0.copy(); M[np.diag_indices(N)]-=yd; addA3(M,T,y3,-1.); 
        if len(E): addB(M,E,sg,lam,-1.)
        lm=np.linalg.eigvalsh(M)[0]; bd=(yd.sum()-y3.sum()-lam.sum()+N*min(0,lm))*sc+K; 
        if bd>best: best=bd; np.savez(fn[:-4]+'_cert.npz',yd=yd*sc,y3=y3*sc,lam=lam*sc,E=E,sg=sg,bound=bd)
        np.savez('work/snap/r%d_%02d.npz'%(n,rnd%10),yd=yd*sc,y3=y3*sc,lam=lam*sc,E=E,sg=sg,bound=bd)
        print('it',it,'bound',round(bd+half,1),'best',round(best+half,1),'gap %.2e'%((ub-best)/(best+half)),'obj',round((C0*Z).sum()*sc+K+half,1),'rp %.1e rd %.1e sig %.2g'%(rp,rd_,sig),'cuts',len(E),'act',int((lam>0).sum()),'lmin %.1e'%lm,'%.0fs'%(time.time()-t0),flush=True)
        # cut management
        if len(E):
            keep=(lam>0)|(Bz(Z,E,sg)<-1+.02); E,sg,lam=E[keep],sg[keep],lam[keep]
        keys={tuple(e) for e in E.tolist()}; thr=.02
        A=[a for a in septri(Z,thr,400,SG) if len(a)]; L=[a for a in sepls(Z,T,thr,60) if len(a)] if (rnd%6==0 or lastL>0) else []; lastL=sum(len(a) for a in L); new=[]
        A=np.concatenate(A) if A else np.zeros((0,4)); L=np.concatenate(L) if L else np.zeros((0,4)); nA,nL=len(A),len(L); A=A[np.argsort(A[:,0])[:maxc//4]]; L=L[np.argsort(L[:,0])[:maxc//4]]
        a=A[:,1].astype(np.int64)//N; b=A[:,1].astype(np.int64)%N; cc=A[:,2].astype(np.int64); E1=np.stack([a,b,a,cc,b,cc],1); s1=SG[A[:,3].astype(int)] if len(A) else np.zeros((0,3))
        t=L[:,1].astype(np.int64); m=L[:,2].astype(np.int64); E2=np.stack([T[t,0],m,T[t,2],m,T[t,1],m],1) if len(L) else np.zeros((0,6),np.int64); s2=L[:,3:4]*np.array([[1.,1.,-1.]])
        En=np.concatenate([E1,E2]); sn=np.concatenate([s1,s2]); kp=np.array([tuple(e) not in keys for e in En.tolist()],bool) if len(En) else np.zeros(0,bool); En,sn=En[kp],sn[kp]
        E=np.concatenate([E,En]); sg=np.concatenate([sg,sn]); lam=np.r_[lam,np.zeros(len(En))]; dB=colw(N,E) if len(E) else np.zeros(0); rnd+=1; inner=40
        print('   violated tri',nA,'ls',nL,'max viol %.2f %.2f'%(-1-A[0,0] if len(A) else 0,-1-L[0,0] if len(L) else 0),'added',len(En),flush=True)
        if time.time()-last>120 or time.time()-t0>tl: np.savez(fn,Z=Z.astype(np.float32),S=S.astype(np.float32),yd=yd,y3=y3,sig=sig,best=best,E=E,sg=sg,lam=lam); last=time.time()
        if time.time()-t0>tl: break
    print('FINAL n',n,'bound',best+half,'ub',ub+half,'gap',(ub-best)/(best+half),flush=True)
if __name__=='__main__':
    nb.set_num_threads(3); main(int(sys.argv[1]),float(sys.argv[2]),len(sys.argv)>3)
