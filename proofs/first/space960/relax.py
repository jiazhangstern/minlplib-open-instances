"""space960: relaxation R = McCormick + energy cuts (tangents), kept in a class; test of bound tightening at a cost limit"""
import numpy as np,highspy,time,sys; from scipy import sparse
d=np.load('sp.npz'); W,Q,F=d['W'],d['Q'],d['F']; n,m=960,737; W=np.where(abs(W)>1e-9,W,0); Q=np.where(abs(Q)>1e-9,Q,0); inf=highspy.kHighsInf; c=.025
class R:
    def __init__(o,slo,shi,alo,ahi,ulo,uhi):
        o.slo,o.shi,o.alo,o.ahi,o.ulo,o.uhi=slo,shi,alo,ahi,ulo,uhi; I=sparse.eye(n,format='csr'); Z=sparse.csr_matrix((n,n)); Zu=sparse.csr_matrix((n,m)); rl=[np.zeros(n),F]; ru=[np.zeros(n),F]
        B=[sparse.hstack([sparse.csr_matrix(W),-I,Z,Z,Z]),sparse.hstack([sparse.csr_matrix((m,m+n)),sparse.csr_matrix(Q),sparse.csr_matrix((m,2*n))])]
        for ca,ss,sg in ((alo,slo,1),(ahi,shi,1),(ahi,slo,-1),(alo,shi,-1)): B.append(sparse.hstack([Zu,sparse.diags(-ca),I,sparse.diags(-ss),Z])); v=-ca*ss; rl.append(v if sg>0 else np.full(n,-inf)); ru.append(np.full(n,inf) if sg>0 else v)
        B.append(sparse.hstack([sparse.csr_matrix(-F[None,:]),sparse.csr_matrix((1,3*n)),sparse.csr_matrix(np.full((1,n),c))])); rl.append([-inf]); ru.append([0.])
        M=sparse.vstack([sparse.csr_matrix(b) for b in B]).tocsc(); lp=highspy.HighsLp(); nv=m+4*n; lp.num_col_=nv; lp.num_row_=M.shape[0]; lp.col_cost_=np.r_[np.zeros(m+2*n),np.ones(n),np.zeros(n)]; lp.col_lower_=np.r_[ulo,slo,np.full(n,-125.),alo,np.zeros(n)]; lp.col_upper_=np.r_[uhi,shi,np.full(n,250.),ahi,np.full(n,6250.)]
        lp.row_lower_=np.concatenate(rl); lp.row_upper_=np.concatenate(ru); lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=M.indptr; lp.a_matrix_.index_=M.indices; lp.a_matrix_.value_=M.data
        o.h=highspy.Highs(); o.h.setOptionValue('output_flag',False); o.h.setOptionValue('threads',1); o.h.passModel(lp); o.nv=nv; o.cuts=0; o.C=[]
    def cut(o,e,p,q):   # y >= L/D (2p(Hs-f) - p^2 (H-a)) + H/D (2q(f-Ls) - q^2 (a-L))
        L,H=o.alo[e],o.ahi[e]; D=H-L; o.C.append((e,p,q)); o.h.addRow(-L/D*p*p*H+H/D*q*q*L,inf,4,np.array([m+3*n+e,m+e,m+n+e,m+2*n+e],np.int32),np.array([1.,-2*H*L/D*(p-q),2*L/D*p-2*H/D*q,-L/D*p*p+H/D*q*q]))
    def run(o,rounds=40,tol=1e-3):
        for r in range(rounds):
            o.h.run(); st=o.h.modelStatusToString(o.h.getModelStatus())
            if st!='Optimal': return None if 'nfeasible' in st else st
            x=np.array(o.h.getSolution().col_value); o.x=x; s,f,a,y=x[m:m+n],x[m+n:m+2*n],x[m+2*n:m+3*n],x[m+3*n:]; L,H=o.alo,o.ahi; D=H-L; p=(H*s-f)/np.maximum(H-a,1e-9); r_=(f-L*s)/np.maximum(a-L,1e-9); p=np.where(H-a<1e-7,r_,p); r_=np.where(a-L<1e-7,p,r_); p=np.clip(p,o.slo,o.shi); r_=np.clip(r_,o.slo,o.shi); g=L/D*(2*p*(H*s-f)-p*p*(H-a))+H/D*(2*r_*(f-L*s)-r_*r_*(a-L))-y; k=0
            for e in np.nonzero(g>tol*(1+y))[0]: o.cut(e,p[e],r_[e]); k+=1
            o.cuts+=k
            if not k: break
        return o.h.getInfo().objective_function_value
    def limit(o,C): o.h.addRow(-inf,C,n,np.arange(m+2*n,m+3*n,dtype=np.int32),np.ones(n))
    def ext(o,j,sg,rounds=6):   # sg=1: smallest value of variable j ; -1: largest
        o.h.changeColCost(j,float(sg)); v=o.run(rounds); o.h.changeColCost(j,0.); return None if v is None else sg*v
    def noobj(o): [o.h.changeColCost(m+2*n+e,0.) for e in range(n)]
if __name__=="__main__" and len(sys.argv)>1:
    r=R(np.full(n,-12.5),np.full(n,25.),np.ones(n),np.full(n,10.),np.full(m,-15.),np.full(m,15.)); t=time.time(); v=r.run(); print('root',v,'cuts',r.cuts,'%.0fs'%(time.time()-t),flush=True); C=float(sys.argv[1]); r.limit(C); r.noobj(); g=np.random.default_rng(0)
    for e in g.choice(n,14,replace=False):
        t=time.time(); lo,hi=r.ext(m+e,1),r.ext(m+e,-1); a=r.ext(m+2*n+e,-1); a0=r.ext(m+2*n+e,1); print(e,'s in [%.2f,%.2f] a in [%.2f,%.2f] %.0fs'%(lo,hi,a0,a,time.time()-t),flush=True)
