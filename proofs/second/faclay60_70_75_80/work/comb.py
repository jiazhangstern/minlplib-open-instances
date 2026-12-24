"""best combination of stored dual certificates (bundle in the small space).  python comb.py n SECONDS"""
import sys,glob; sys.path[:0]=['work','.']
from sdpf import *; import scipy.linalg as sl, highspy
from scipy.optimize import minimize
nb.set_num_threads(2)
def load(n):
    k,l,c=rd(n); idx=np.zeros((n,n),np.int64); N=0
    for i in range(n):
        for j in range(i+1,n): idx[i,j]=idx[j,i]=N; N+=1
    C,K=setup(n,l,c,idx); half=sum(c[i,j]*(l[i]+l[j])/2 for i in range(n) for j in range(i+1,n)); return N,C,K+half,trip(n,idx)
def union(files,N):
    keys={}; Es=[]; Ss=[]; L=[]
    for f in files:
        d=np.load(f); E,s,lam=d['E'],d['sg'],d['lam']; q=np.empty(len(E),np.int64)
        code=[hash((tuple(e),tuple(t))) for e,t in zip(E.tolist(),s.tolist())]
        for i,c_ in enumerate(code):
            j=keys.get(c_)
            if j is None: j=len(keys); keys[c_]=j; Es.append(E[i]); Ss.append(s[i])
            q[i]=j
        L.append((d['yd'],d['y3'],q,lam,float(d['bound'])))
    m=len(keys); return np.array(Es),np.array(Ss),[(a,b,np.bincount(q,lam,m),bd) for a,b,q,lam,bd in L]
def main(n,tl):
    t0=time.time(); N,C,K,T=load(n); files=sorted(glob.glob('work/snap/r%d_*.npz'%n)+glob.glob('work/snap/best%d.npz'%n)); E,S,D=union(files,N); r=len(D); print('n',n,'certificates',r,'cuts in union',len(E),'bounds',[round(d[3]+K-setupK(C,K,d),1) if False else round(d[3],1) for d in D],flush=True)
    Yd=np.array([d[0] for d in D]); Y3=np.array([d[1] for d in D]); Lm=np.array([d[2] for d in D])
    def slack(yd,y3,lam): M=C.copy(); M[np.diag_indices(N)]-=yd; addA3(M,T,y3,-1.); addB(M,E,S,lam,-1.); return M
    best=[-1e99,None]
    def theta(a):
        yd=a@Yd; y3=a@Y3; lam=np.maximum(0,a@Lm); M=slack(yd,y3,lam); w,V=sl.eigh(M,subset_by_index=[0,5],driver='evr'); v=V[:,0]; val=yd.sum()-y3.sum()-lam.sum()+K+N*min(0,w[0])
        # supergradient in a:  d/da_r [b'y_r] - N v' (A*y_r) v
        g=np.empty(r); act=(a@Lm)>0; q=v[E[:,0]]*v[E[:,1]]*S[:,0]+v[E[:,2]]*v[E[:,3]]*S[:,1]+v[E[:,4]]*v[E[:,5]]*S[:,2]; vA=v[T[:,0]]*v[T[:,2]]-v[T[:,0]]*v[T[:,1]]-v[T[:,1]]*v[T[:,2]]
        for i in range(r): g[i]=Yd[i].sum()-Y3[i].sum()-Lm[i][act].sum()-(N*((v*v)@Yd[i]+vA@Y3[i]+(q*act)@Lm[i]) if w[0]<0 else 0)
        if val>best[0]: best[0]=val; best[1]=(yd,y3,lam)
        return val,g,w
    # level bundle in a (sum a = 1)
    cuts=[]; c0=np.zeros(r); c0[int(np.argmax([d[3] for d in D]))]=1.; rad=1.5; cen=c0; fc,g,w=theta(c0); cuts.append((c0.copy(),fc,g)); print('start',fc,w.round(3),flush=True)
    while time.time()-t0<tl:
        # proximal step via small QP solved with clarabel
        import clarabel,scipy.sparse as sp
        A=np.zeros((len(cuts)+1+2*r,r+1)); b=np.zeros(len(A)); A[0,:r]=1; b[0]=1
        for i,(x,f,g_) in enumerate(cuts): A[1+i,r]=1; A[1+i,:r]=-g_; b[1+i]=f-g_@x
        o=1+len(cuts); A[o:o+r,:r]=np.eye(r); b[o:o+r]=cen+rad; A[o+r:o+2*r,:r]=-np.eye(r); b[o+r:]=rad-cen; sc=np.abs(A).max(1); st=clarabel.DefaultSettings(); st.verbose=False
        s=clarabel.DefaultSolver(sp.csc_matrix((r+1,r+1)),np.r_[np.zeros(r),-1.],sp.csc_matrix(A/sc[:,None]),b/sc,[clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(len(A)-1)],st).solve(); x=np.array(s.x)[:r]; pred=s.x[r]
        f,g,w=theta(x); cuts.append((x.copy(),f,g)); 
        if f>fc+.1*(pred-fc): cen,fc=x,f; rad=min(20,rad*1.5)
        else: rad*=.6
        print('  %.0fs value %.1f best %.1f predicted %.1f radius %.2g eig'%(time.time()-t0,f,best[0],pred,rad),w[:3].round(3),flush=True)
        if pred-fc<1 or rad<1e-3: break
    yd,y3,lam=best[1]; keep=lam>0; np.savez('work/snap/best%d.npz'%n,yd=yd,y3=y3,lam=lam[keep],E=E[keep],sg=S[keep],bound=best[0]); print('BEST',best[0],'%.0fs'%(time.time()-t0))
if __name__=='__main__': main(int(sys.argv[1]),float(sys.argv[2]))
