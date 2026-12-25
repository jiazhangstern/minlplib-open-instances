"""burn-up level bound (LP).  For every level value Kq in [Kf-al*(T-1)/nf, Kf]:
   sum_i min(g_i/k , P_i/Kq)  >= 1/Kf + al*(nf/(T-1))*phi_q((T-1)/nf) - al*f/(2 Kq^2)         g=GP
 with m_q(C) = (1/al)(1/max(K(C),Kq)-1/Kf), K(C)=Kf-al C, phi_q=int m_q.  largest k with a feasible P"""
import sys,time; sys.path[:0]=['work','.']
from nb2 import *; import highspy
def rhs(Kq,Kf,al,T,nf,f):
    # average of 1/max(K,Kq) for K uniform on [K0,Kf], K0=Kf-al(T-1)/nf
    K0=Kf-al*(T-1)/nf; L=Kf-K0; q=max(Kq,K0); av=(np.log(Kf/q)+(q-K0)/q)/L; return av-al*f/(2*Kq**2)
def feas(G,f,k,qs,rh,Kf=1.2,plo=0.):
    n=len(G); Q=len(qs); GS=sp.csr_matrix(G); I=sp.identity(n,format='csr'); m=n*(1+Q)
    rows=[sp.hstack([k*I-Kf*GS,sp.csr_matrix((n,n*Q))])]; up=[np.zeros(n)]
    for a,q in enumerate(qs):
        S=sp.lil_matrix((n,n*Q)); S=sp.hstack([sp.csr_matrix((n,n*a)),I,sp.csr_matrix((n,n*(Q-1-a)))])
        rows.append(sp.hstack([-GS/k,S])); up.append(np.zeros(n)); rows.append(sp.hstack([-I/q,S])); up.append(np.zeros(n))
    # maximise slack s: sum u_a - rh_a >= s
    A=sp.vstack(rows).tocsr(); A=sp.hstack([A,sp.csr_matrix((A.shape[0],1))]).tocsr(); E=sp.lil_matrix((Q+1,m+1)); 
    for a in range(Q): E[a,n*(1+a):n*(2+a)]=-1; E[a,m]=1
    E[Q,:n]=1; A=sp.vstack([A,E.tocsr()]).tocsc(); lo=np.r_[np.full(A.shape[0]-1,-1e30),1.]; hi=np.r_[np.concatenate(up),-np.array(rh),1.]
    lp=highspy.HighsLp(); lp.num_col_=m+1; lp.num_row_=A.shape[0]; lp.col_cost_=np.r_[np.zeros(m),1.]; lp.sense_=highspy.ObjSense.kMaximize; lp.col_lower_=np.r_[np.full(n,plo),np.zeros(m-n),-10.]; lp.col_upper_=np.r_[np.full(n,f),np.full(m-n,1e30),10.]; lp.row_lower_=lo; lp.row_upper_=hi; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data
    H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); H.passModel(lp); H.run(); st=H.getModelStatus()
    if st!=highspy.HighsModelStatus.kOptimal: return None,None,None
    s=H.getSolution(); x=np.array(s.col_value); return x[m],x[:n],np.array(s.row_dual)
def solve(nm,Q=10,it=16,lo=1.1,hi=1.21):
    D,G,n,T,al,f=load(nm); nf=NF[nm]; K0=1.2-al*(T-1)/nf; qs=[K0-(1.2-K0)*.0+(1.2-K0)*(a/Q) for a in range(Q)]+[K0*.97,K0*.9]; rh=[rhs(q,1.2,al,T,nf,f) for q in qs]
    for _ in range(it):
        k=(lo+hi)/2; s,P,z=feas(G,f,k,qs,rh)
        if s is not None and s>=0: lo=k; keep=P
        else: hi=k
    K=lo*keep/(G@keep); return hi,keep,K,K0
if __name__=='__main__':
    best={'nuclear10b':1.1765341,'nuclear14a':1.1297097,'nuclear25':1.1207143,'nuclear49':1.1514929}; nm=sys.argv[1]; t0=time.time(); hi,P,K,K0=solve(nm); print('%s bound k<=%.6f best %.6f gap %.3f%%'%(nm,hi,best[nm],100*(hi/best[nm]-1)),'K0 %.4f'%K0,'at cap',(P>NF[nm]*0+load(nm)[5]-1e-7).sum(),'K hist',np.histogram(K,bins=6,weights=P)[0].round(2),np.histogram(K,bins=6)[1].round(3),'%.0fs'%(time.time()-t0),flush=True)
