"""sdpM.py OUT EPS: quadratic form M on 2x2 patches (20x20): maximises the summed effective energies for several uniform states (stress direction, density) subject to
 (a) K^+/4 + M positive definite on every allowed pattern, (b) sum over patches <= -EPS |f|^2 on all equilibrium fields of the infinite mesh (Fourier, wave vectors added until a fine grid is satisfied)"""
from sdp0 import *
import sys,time
out,eps=(sys.argv[1],float(sys.argv[2])) if __name__=='__main__' else ('x.npy',1e-3); ang=[0,45,90,135]; TH=[.25,.5,.75]; st=[(a,t) for a in ang for t in TH]; pats=nochk
def solve(KV):
    nv=nM+22*len(st); q=np.zeros(nv); A=[];b=[];cones=[]
    def psd(const,co,cols,kk): B=np.zeros((kk*(kk+1)//2,nv)); B[:,cols]=-np.array([svec(c) for c in co]).T; A.append(sparse.csr_matrix(B)); b.append(svec(const)); cones.append(clarabel.PSDTriangleConeT(kk))
    for z,(ag,th) in enumerate(st):
        o=nM+22*z; Fb=np.zeros(20)
        for e in range(4): Fb[5*e+1]=np.cos(np.radians(ag)); Fb[5*e+2]=np.sin(np.radians(ag))
        q[:nM]+=Mlin(Fb[:,None]).real[:,0,0]*th; q[o:o+20]=-2*Fb*th; q[o+20]=th; q[o+21]=th*th      # weight th: gains at small density are larger
        for p in pats:
            S=[5*e+i for e in p for i in range(5)]; k=len(S)
            if k==0: r=np.zeros((1,nv)); r[0,o+20]=-1; A.append(sparse.csr_matrix(r)); b.append(np.zeros(1)); cones.append(clarabel.NonnegativeConeT(1)); continue
            C=np.zeros((k+1,k+1)); C[:k,:k]=np.diag(np.tile(Kp,len(p))/4)-1e-4*np.eye(k); co=np.zeros((nM+22,k+1,k+1)); L=np.zeros((20,k+1)); L[S,range(k)]=1; co[:nM]=Mlin(L).real
            for a,s in enumerate(S): co[nM+s,a,k]=co[nM+s,k,a]=1
            co[nM+20,k,k]=1; co[nM+21,k,k]=len(p)/4; psd(C,co,np.r_[np.arange(nM),np.arange(o,o+22)],k+1)
    for kv in KV:
        N=null(np.array(kv)); Ph=np.vstack([np.exp(1j*(np.array(kv)@o))*np.eye(5) for o in off])@N; k=N.shape[1]; co=-Mlin(Ph); R=np.zeros((nM,2*k,2*k)); R[:,:k,:k]=co.real; R[:,k:,k:]=co.real; R[:,:k,k:]=-co.imag; R[:,k:,:k]=co.imag; psd(-eps*np.eye(2*k),R,np.arange(nM),2*k)
    s=clarabel.DefaultSettings(); s.verbose=False; s.max_threads=1; s.tol_gap_rel=1e-6; s.tol_feas=1e-7; s.max_iter=80
    sol=clarabel.DefaultSolver(sparse.csc_matrix((nv,nv)),q,sparse.vstack(A).tocsc(),np.concatenate(b),cones,s).solve(); x=np.array(sol.x); M=np.zeros((20,20))
    for v,(i,j) in zip(x[:nM],iu): M[i,j]=M[j,i]=v
    W=[2*x[nM+22*z:nM+22*z+20]@FB(ag)-x[nM+22*z+20]-th*x[nM+22*z+21]-FB(ag)@M@FB(ag) for z,(ag,th) in enumerate(st)]; return M,W,sol.status
def FB(ag): F=np.zeros(20); F[1::5]=np.cos(np.radians(ag)); F[2::5]=np.sin(np.radians(ag)); return F
def qk(M,kv): N=null(np.array(kv)); Ph=np.vstack([np.exp(1j*(np.array(kv)@o))*np.eye(5) for o in off])@N; return np.linalg.eigvalsh(Ph.conj().T@M@Ph)[-1]
fine=[(np.pi/60*a,np.pi/60*c) for a in range(61) for c in range(-60,61) if (a or c)]+[(r*np.cos(z),r*np.sin(z)) for r in (.001,.01,.03) for z in np.linspace(0,np.pi,36,endpoint=False)]
if __name__=='__main__':
    KV=[(np.pi/6*a,np.pi/6*c) for a in range(7) for c in range(-6,7) if not((a==0 or a==6) and c<0) and (a or c)]+[(.02*np.cos(z),.02*np.sin(z)) for z in np.linspace(0,np.pi,16,endpoint=False)]
    for it in range(12):
        t=time.time(); M,W,s=solve(KV); v=np.array([qk(M,k) for k in fine]); print('round',it,'points',len(KV),s,'worst on the fine grid %.2e'%v.max(),'%.0fs'%(time.time()-t),flush=True)
        np.save(out,M); bad=np.argsort(-v); 
        if v[bad[0]]<=-.5*eps: break
        add=0; sel=[]
        for i in bad:
            if v[i]<=-.7*eps or add>=14: break
            if all(np.hypot(fine[i][0]-a,fine[i][1]-c)>.12*max(.02,min(1,np.hypot(*fine[i]))) for a,c in sel): sel.append(fine[i]); add+=1
        KV+=sel
    for (ag,th),w in zip(st,W): a=1/3.0769231/th; print('angle',ag,'density',th,'now %.4f proved %.4f share of the ideal gain %.2f'%(a,w,(w-a)/((1/th-1)*.175)))
    print('smallest eigenvalue of K^+/4+M on the patterns',min(np.linalg.eigvalsh((np.diag(np.tile(Kp,4))/4+M)[np.ix_(S,S)])[0] for p in pats if p for S in [[5*e+i for e in p for i in range(5)]]),'|M|',abs(M).max())
