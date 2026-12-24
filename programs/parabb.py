"""parabol_p: branch and bound over the few concave directions.
With d>0 fixed, v_i^2 = u_i-L_i v-c_i lets d_i v_i^2 be added to the cost and its linear value subtracted; Q0+diag(d) then has r negative (generalised) directions t_j=a_j'v,
-s_j t_j^2 is replaced by its chord on the node's range of t_j.  Node bound = Lagrangian value, exact minimum over v (H positive definite) and over each u in [0,1], valid for any multipliers."""
src=open('parab4.py').read().split("if __name__=='__main__':")[0]; exec(src); import clarabel,heapq,multiprocessing as mp
true=lambda v:v@Q0@v+q0@v+c00+w2@uv(v)**2+w1@uv(v); UB=float(X[ob]); th=float(sys.argv[3]) if len(sys.argv)>3 else 0.; import os; d=np.maximum(np.load('runs/parab4_0.npz')['lam'],1e-6); d=np.maximum(th*d+(1-th)*np.load('runs/parab_lt.npy'),1e-6) if os.path.exists('runs/parab_lt.npy') else d
D=np.sqrt(d); g1,G1=np.linalg.eigh(Q0/np.outer(D,D)); EPS=1e-3; J=np.nonzero(g1<-1+EPS)[0]; A_=(G1[:,J]*D[:,None]).T; sg=-(g1[J]+1-EPS); r_=len(J); Qc=Q0+np.diag(d)+(A_.T*sg)@A_; Qc=(Qc+Qc.T)/2; qc=q0+L.T@d; kc=c00+c@d            # cost = v'Qc v+qc'v+kc - sum sg t^2 - d'u + w2u^2+w1u
def safe_(lam,mu,al,be,lo,hi):      # al>=0 for t>=lo, be>=0 for t<=hi, lam>=0 extra weight on v_i^2+..-u_i
    H=Qc+np.diag(lam); e=np.linalg.eigvalsh(H)[0]
    if e<=1e-9: return -np.inf
    gg=qc+L.T@lam+mu*h+A_.T@(be-al-sg*(lo+hi)); k0=kc+c@lam+mu*h0+al@lo-be@hi+sg@(lo*hi); vs=-np.linalg.solve(2*H,gg); val=vs@H@vs+gg@vs; res=2*H@vs+gg; p=w1-d-lam; ub=np.clip(-p/(2*w2),0,1); return k0+val-(res@res)/(4*e)-1e-10+(w2*ub**2+p*ub).sum()
Pm=sp.triu(sp.csc_matrix(sp.block_diag([2*Qc,sp.diags(2*w2)]))).tocsc()
def cones_():
    R=[];b=[];                                  # h row, u box, t box, then cones ||(2v_i, 1-s_i)||<=1+s_i, s_i=u_i-L_i v-c_i
    R.append(np.r_[h,np.zeros(N)][None]);b.append([-h0]); I=np.eye(N); Z=np.zeros((N,N)); R.append(np.hstack([Z,I]));b.append(np.ones(N)); R.append(np.hstack([Z,-I]));b.append(np.zeros(N)); R.append(np.hstack([-A_,np.zeros((r_,N))]));b.append(np.zeros(r_)); R.append(np.hstack([A_,np.zeros((r_,N))]));b.append(np.zeros(r_)); m1=1+2*N+2*r_; C=np.zeros((3*N,2*N)); bb=np.zeros(3*N)
    for i in range(N): s_=np.r_[-L[i],I[i]]; C[3*i]=-s_; bb[3*i]=1-c[i]; C[3*i+1,i]=-2; C[3*i+2]=s_; bb[3*i+2]=1+c[i]
    return sp.csc_matrix(np.vstack(R+[C])),np.concatenate(b+[bb]),m1
Am,bm,m1=cones_(); it=1+2*N
def solve(lo,hi,obj=None):
    b=bm.copy(); b[it:it+r_]=-lo; b[it+r_:it+2*r_]=hi; o=clarabel.DefaultSettings(); o.verbose=False; o.max_threads=1; SCL=1e2; qv=np.r_[qc-A_.T@(sg*(lo+hi)),w1-d]
    s=clarabel.DefaultSolver(Pm*SCL,qv*SCL,Am,b,[clarabel.NonnegativeConeT(m1)]+[clarabel.SecondOrderConeT(3)]*N,o).solve(); st=str(s.status)
    if st=='PrimalInfeasible': return np.inf,None,st
    z=np.array(s.z)/SCL; x=np.array(s.x); zc=z[m1:].reshape(N,3); lam=np.maximum(zc[:,0]-zc[:,2],0); return safe_(lam,max(z[0],0),np.maximum(z[it:it+r_],0),np.maximum(z[it+r_:it+2*r_],0),lo,hi),x[:N],st
def primal(v):
    U_=np.clip(uv(v),0,1); w=v.copy()
    for _ in range(20): w=w-np.linalg.solve(np.diag(2*w)+L,w**2+L@w+c-U_)
    return true(w) if abs(w**2+L@w+c-U_).max()<1e-11 and h@w+h0<=1e-9 else np.inf
def job(a):
    lo,hi=a; v,x,st=solve(lo,hi); return v,x,st,(primal(x) if x is not None else np.inf)
if __name__=='__main__':
    TL=float(sys.argv[1]); NW=int(sys.argv[2]); z_=np.load('runs/parab4_0.npz'); l,u_=z_['l'],z_['u']; lo=np.minimum(A_*l,A_*u_).sum(1); hi=np.maximum(A_*l,A_*u_).sum(1); thr=UB*(1-9e-5); t1=time.time(); assert (A_@v0>=lo).all() and (A_@v0<=hi).all()
    print('directions',r_,'weights',sg,'min eig Qc %.1e'%np.linalg.eigvalsh(Qc)[0]); v,x,st,pu=job((lo,hi)); print('root',v,st,'rounded point',pu,'time per solve %.2f'%(time.time()-t1),'UB',UB,flush=True); chk=float(v0@Qc@v0+qc@v0+kc-sg@(A_@v0)**2-d@uv(v0)+w2@uv(v0)**2+w1@uv(v0)); assert abs(chk-UB)<1e-9,chk
    pool=mp.get_context('fork').Pool(NW); H=[(v,0,lo,hi,x)]; k=0; nd=1; best=min(UB,pu); pr=time.time()
    while H and H[0][0]<best*(1-9e-5) and time.time()-t1<TL:
        B=[]
        while H and len(B)<2*NW and H[0][0]<best*(1-9e-5):
            v,_,lo,hi,x=heapq.heappop(H); t=A_@x; gap=sg*np.maximum((t-lo)*(hi-t),0); j=int(gap.argmax()); m_=min(max(t[j],lo[j]+.15*(hi[j]-lo[j])),hi[j]-.15*(hi[j]-lo[j])); h2=hi.copy(); h2[j]=m_; l2=lo.copy(); l2[j]=m_; B+=[(v,lo,h2),(v,l2,hi)]
        for (pv,lo,hi),(v,x,st,pu) in zip(B,pool.map(job,[(a[1],a[2]) for a in B],chunksize=1)):
            nd+=1; k+=1
            if pu<best-1e-9: best=pu; np.save('runs/parab_best.npy',x); print('   better point',best,flush=True)
            v=max(v,pv)
            if x is None and v<np.inf: x=np.zeros(N)
            if v<best*(1-9e-5): heapq.heappush(H,(v,k,lo,hi,x))
        if time.time()-pr>10: pr=time.time(); print('  nodes',nd,'open',len(H),'bound',H[0][0] if H else best*(1-9e-5),'best',best,'%.0fs'%(pr-t1),flush=True)
    b=min(H[0][0],best*(1-9e-5)) if H else best*(1-9e-5); print('FINAL bound',b,'best',best,'rel gap %.2e'%((best-b)/best),'nodes',nd,'open',len(H),'%.0fs'%(time.time()-t1))
