"""dosemin3d: multistart sequential LP over 6 shot centres (18 coordinates) and 8 intensities (at most 7 non-zero)"""
import numpy as np,highspy,time,sys; from scipy.special import ndtr
Q=np.load('runs/op/d3.npy'); nv=len(Q); CT=np.array([52.8275134408581,244.563415022846]); CW=np.array([CT[t] for t in (0,1,0,1,1,0,0,1)]); LO=np.array([78,57,98.]); HI=np.array([102,79,119.]); SH=[(0,0),(1,0),(0,1),(1,1),(1,2),(0,3),(0,4),(1,5)]  # (type, centre)
def dose(t,p,g=True):
    q=Q[:,19*t:19*t+19]; f=q[:,0].copy(); G=np.zeros((nv,3))
    for h in (0,1):
        s=q[:,[7+6*h+2*d+1 for d in range(3)]]; c=q[:,[7+6*h+2*d for d in range(3)]]; u=s*p-c; r=np.sqrt(.001+(u**2).sum(1)); a,b,k=q[:,1+3*h],q[:,2+3*h],q[:,3+3*h]; z=-b+k*r; f-=a*ndtr(z)
        if g: G-=(a/np.sqrt(2*np.pi)*np.exp(-z*z/2)*k/r)[:,None]*u*s
    return f,G
def full(C,w): return sum(w[i]*dose(t,C[c],False)[0] for i,(t,c) in enumerate(SH))
inf=highspy.kHighsInf
def lp(C,w,off,rad):
    n=nv+18+8; A=np.zeros((nv,n)); A[:,:nv]=0; b=np.zeros(nv)
    for i,(t,c) in enumerate(SH):
        f,G=dose(t,C[c]); A[:,nv+18+i]+=f; A[:,nv+3*c:nv+3*c+3]+=w[i]*G
    from scipy.sparse import csr_matrix,vstack,hstack,eye
    D=csr_matrix(A[:,nv:]); q=A[:,nv:].sum(0); q[18:]-=CW; M=vstack([hstack([eye(nv),D]),hstack([csr_matrix((nv,nv)),D]),csr_matrix(np.r_[np.zeros(nv),q][None])]).tocsc(); L=highspy.HighsLp(); L.num_col_=n; L.num_row_=2*nv+1; L.col_cost_=np.r_[np.ones(nv),np.zeros(26)]
    dl=np.maximum(LO-C,-rad).ravel(); du=np.minimum(HI-C,rad).ravel(); wu=np.full(8,1.6); wu[off]=0; L.col_lower_=np.r_[np.zeros(nv),dl,np.maximum(0,np.minimum(w-rad*.3,wu))]; L.col_upper_=np.r_[np.full(nv,2.),du,np.minimum(wu,w+rad*.3)]
    base=-(A[:,nv:nv+18]@np.zeros(18)).sum(); L.row_lower_=np.r_[np.ones(nv),np.full(nv,-inf),0.]; L.row_upper_=np.r_[np.full(nv,inf),np.full(nv,2.),inf]; L.a_matrix_.format_=highspy.MatrixFormat.kColwise; L.a_matrix_.start_=M.indptr; L.a_matrix_.index_=M.indices; L.a_matrix_.value_=M.data
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.passModel(L); h.run(); x=np.array(h.getSolution().col_value)
    if h.modelStatusToString(h.getModelStatus())!='Optimal' or len(x)==0: return None
    return C+x[nv:nv+18].reshape(6,3),x[nv+18:]
def merit(C,w): d=full(C,w); return np.maximum(0,1-d).sum()+50*np.maximum(0,d-2).sum()+3*max(0,(CW*w).sum()-d.sum())
def local(C,w,off,tl=1e9):
    rad=3.; m=merit(C,w)
    while rad>1e-7:
        r=lp(C,w,off,rad)
        if r is None: rad*=.5; continue
        m2=merit(*r)
        if m2<m-1e-10*max(1,m): gain=(m-m2)/max(m,1e-9); C,w=r; m=m2; rad=min(4.,rad*1.5) if gain>.02 else rad
        else: rad*=.35
        if rad<.05 and m>4: break
    return C,w,m
if __name__=='__main__':
    seed=int(sys.argv[1]); TL=float(sys.argv[2]); g=np.random.default_rng(seed); t0=time.time(); best=1e9; n=0; pool=[]
    while time.time()-t0<TL:
        if pool and g.random()<.6:
            m,C,w,off=pool[g.integers(len(pool))]; C=C.copy(); w=w.copy(); k=g.integers(6); C[k]=LO+(HI-LO)*g.random(3) if g.random()<.5 else np.clip(C[k]+g.normal(size=3)*4,LO,HI)
            if g.random()<.4: k2=g.integers(6); C[[k,k2]]=C[[k2,k]]
            if g.random()<.3: off=int(g.integers(8))
        else: C=LO+(HI-LO)*g.random((6,3)); w=np.full(8,1.2); off=int(g.integers(8))
        w=np.minimum(w,1.6); w[off]=0; C,w,m=local(C,w,off); n+=1; pool.append((m,C,w,off)); pool.sort(key=lambda a:a[0]); pool=pool[:12]
        if m<best-1e-9: best=m; np.savez('runs/op/d3_%d.npz'%seed,C=C,w=w,off=off,m=m); print('seed',seed,'start',n,'best %.8f'%best,'off',off,'%.0fs'%(time.time()-t0),flush=True)
    print('seed',seed,'END starts',n,'best',best)
