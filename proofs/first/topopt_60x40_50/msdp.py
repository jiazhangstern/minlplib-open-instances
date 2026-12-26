"""msdp.py: linear programs over the admissible set of forms M (20x20, invariant under the 8 symmetries of the square):
 (a) (1-dl) K^+/4 + M >= 0 on every allowed pattern (dl: relative margin), (b) sum over patches <= -eps |f|^2 on equilibrium fields of the infinite mesh (Fourier)"""
import numpy as np, clarabel, itertools; from scipy import sparse
from tb import sym8, Bm, X4
from sdpM import null, fine, qk, svec, Kp, off, nochk
B=[]
for i in range(20):
    for j in range(i+1):
        e=np.zeros((20,20)); e[i,j]=e[j,i]=1; B.append(sym8(e).ravel())
U,s,Vt=np.linalg.svd(np.array(B),full_matrices=False); BM=[Vt[k].reshape(20,20) for k in range((s>1e-9).sum())]; nb=len(BM)
KV0=[(np.pi/8*a,np.pi/8*c) for a in range(9) for c in range(0,a+1) if (a or c)]+[(.02*np.cos(z),.02*np.sin(z)) for z in np.linspace(0,np.pi/4,5)]
finew=[k for k in fine if 0<=k[1]<=k[0]+1e-9]
class Adm:
    def __init__(o,eps=2e-4,dl=.01): o.eps,o.dl,o.KV=eps,dl,list(KV0)
    def solve(o,D,extra=None):
        """max <D,M> ; extra: list of (const, coeffs over BM) linear rows const + c.x >= t handled by the caller through extra variables"""
        for it in range(8):
            q=-np.array([(D*b).sum() for b in BM]); A=[];b=[];cones=[]
            def psd(const,co): k=len(const); A.append(-np.array([svec(c) for c in co]).T); b.append(svec(const)); cones.append(clarabel.PSDTriangleConeT(k))
            for p in ((0,),(0,1),(0,1,2),(0,1,2,3)): S=[5*e+i for e in p for i in range(5)]; psd(np.diag(np.tile(Kp,len(p))/4)*(1-o.dl),[m[np.ix_(S,S)] for m in BM])
            for kv in o.KV:
                N=null(np.array(kv)); Ph=np.vstack([np.exp(1j*(np.array(kv)@z))*np.eye(5) for z in off])@N; k=N.shape[1]; R=[]
                for m in BM: c=-Ph.conj().T@m@Ph; R.append(np.block([[c.real,-c.imag],[c.imag,c.real]]))
                psd(-o.eps*np.eye(2*k),R)
            s=clarabel.DefaultSettings(); s.verbose=False; s.max_threads=1; sol=clarabel.DefaultSolver(sparse.csc_matrix((nb,nb)),q,sparse.csc_matrix(np.vstack(A)),np.concatenate(b),cones,s).solve(); M=sum(v*m for v,m in zip(sol.x,BM)); v=np.array([qk(M,k) for k in finew]); 
            if v.max()<=-.5*o.eps: break
            for i in np.argsort(-v)[:6]: o.KV.append(finew[i])
        o.info=(str(sol.status),v.max(),len(o.KV)); return M
if __name__=='__main__':
    import time; print('parameters',nb,'fine points',len(finew)); a=Adm(); D=np.zeros((20,20)); M1=sym8(np.load('M1.npy')); t=time.time(); M=a.solve(M1*0+np.outer(np.tile([0,1,0,0,0],4),np.tile([0,1,0,0,0],4))+np.outer(np.tile([0,0,1,0,0],4),np.tile([0,0,1,0,0],4))); print(a.info,'%.1fs'%(time.time()-t),'uniform shear value',np.tile([0,1,0,0,0],4)@M@np.tile([0,1,0,0,0],4),np.tile([0,0,1,0,0],4)@M@np.tile([0,0,1,0,0],4),'M1:',np.tile([0,1,0,0,0],4)@M1@np.tile([0,1,0,0,0],4))
