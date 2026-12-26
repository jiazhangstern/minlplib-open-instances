"""largest effective energy that a translation-invariant quadratic form on overlapping 2x2 patches can prove for a uniform grey region (density th, uniform stress mode)"""
import numpy as np, clarabel, itertools, sys; from scipy import sparse
X=np.array([(0,0),(1,0),(0,1),(1,1)]); ke=np.array([5.7142857,3.0769231,3.0769231,1.978022,1.978022]); Kp=1/ke
def basis():
    v=[]
    for ex,ey,ga in ((1,1,0),(1,-1,0),(0,0,1)):
        u=np.array([[ex*(x-.5)+ga/2*(y-.5),ey*(y-.5)+ga/2*(x-.5)] for x,y in X]).ravel(); v.append(u/np.linalg.norm(u))
    for dd in (0,1): h=np.zeros((4,2)); h[:,dd]=[1,-1,-1,1]; v.append(h.ravel()/2)
    return np.array(v).T
Bm=basis(); off=X
iu=[(i,j) for j in range(20) for i in range(j+1)]; nM=len(iu)
def Mlin(L,R=None):   # coefficient of each M entry in L^* M L (L: 20 x k) -> array (nM,k,k)
    out=np.zeros((nM,L.shape[1],L.shape[1]),complex)
    for q,(i,j) in enumerate(iu):
        a=np.outer(L[i].conj(),L[j]); out[q]=a if i==j else a+np.outer(L[j].conj(),L[i])
    return out
def null(k):
    G=np.zeros((2,5),complex)
    for a,(x,y) in enumerate(X): G+=np.exp(-1j*(k[0]*x+k[1]*y))*Bm[2*a:2*a+2]
    U,s,Vh=np.linalg.svd(G); r=(s>1e-9).sum(); return Vh[r:].conj().T
def svec(A): k=A.shape[-1]; return np.array([A[...,i,j]*(1 if i==j else 2**.5) for j in range(k) for i in range(j+1)])
def prob(mode,th,pats,ng=10,useM=True):
    # vars: M (nM), mu (20), nu, lam   maximise 2 mu.Fb - nu - lam*th - Fb M Fb  ; Fb= mode on all four elements with energy share 1/4 each -> per element
    nv=nM+22; Fb=np.zeros(20); Fb[[5*e+mode for e in range(4)]]=1.; q=np.zeros(nv); ML=Mlin(Fb[:,None]).real[:,0,0]; q[:nM]=ML; q[nM:nM+20]=-2*Fb; q[nM+20]=1; q[nM+21]=th
    A=[];b=[];cones=[]
    def psd(const,co,kk):  # const + sum co x >=0
        A.append(-np.array([svec(c) for c in co]).T); b.append(svec(const)); cones.append(clarabel.PSDTriangleConeT(kk))
    for p in pats:
        S=[5*e+i for e in p for i in range(5)]; k=len(S); 
        if k==0: r=np.zeros((1,nv)); r[0,nM+20]=-1; A.append(r); b.append(np.zeros(1)); cones.append(clarabel.NonnegativeConeT(1)); continue
        C=np.zeros((k+1,k+1)); C[:k,:k]=np.diag(np.tile(Kp,len(p))/4); co=np.zeros((nv,k+1,k+1)); L=np.zeros((20,k+1)); L[S,range(k)]=1; 
        if useM: co[:nM]=Mlin(L).real
        for a,s in enumerate(S): co[nM+s,a,k]=co[nM+s,k,a]=1
        co[nM+20,k,k]=1; co[nM+21,k,k]=len(p)/4; psd(C,co,k+1)
    if useM:
        KV=[(np.pi/ng*a,np.pi/ng*c) for a in range(ng+1) for c in range(-ng,ng+1) if not((a==0 or a==ng) and c<0) and (a or c)]+[(.02*np.cos(z),.02*np.sin(z)) for z in np.linspace(0,np.pi,24,endpoint=False)]
        for kv in KV:
            if 1:
                kv=np.array(kv); N=null(kv); Ph=np.vstack([np.exp(1j*(kv@o))*np.eye(5) for o in off])@N; co=np.zeros((nv,N.shape[1],N.shape[1]),complex); co[:nM]=-Mlin(Ph); k=N.shape[1]
                R=np.zeros((nv,2*k,2*k)); R[:,:k,:k]=co.real; R[:,k:,k:]=co.real; R[:,:k,k:]=-co.imag; R[:,k:,:k]=co.imag; psd(np.zeros((2*k,2*k)),R,2*k)
    s=clarabel.DefaultSettings(); s.verbose=False; s.max_threads=1 if hasattr(s,'max_threads') else 0
    sol=clarabel.DefaultSolver(sparse.csc_matrix((nv,nv)),q,sparse.csc_matrix(np.vstack(A)),np.concatenate(b),cones,s).solve(); return -sol.obj_val/1.,sol.status,np.array(sol.x)
al=[p for r in range(5) for p in itertools.combinations(range(4),r)]; nochk=[p for p in al if p not in ((0,3),(1,2))]
if __name__=='__main__':
    for mode,nm in ((1,'normal stresses of opposite sign'),(2,'shear along the axes')):
        for th in (.5,):
            v0=prob(mode,th,nochk,useM=False); print(nm,'density',th,'plain %.4f'%v0[0],'(1/(3.077 th) = %.4f)'%(1/3.0769231/th),'ideal %.4f'%(1/3.0769231/th+(1/th-1)*.175),flush=True)
            v=prob(mode,th,nochk,6); print('   2x2 patches, no checkerboard: %.4f'%v[0],v[1],flush=True)
