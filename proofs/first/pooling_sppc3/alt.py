"""alternating LPs on the compact model.  Mode Y: q fixed, LP in (y,z).  Mode F: terminal shares s fixed, LP in (F,z)."""
from compact import *; import highspy
class Alt:
    def __init__(s_,b='b5'):
        D=s_.D=compact(b); s_.nS,s_.nT,s_.nL=len(D['su']),len(D['tu']),len(D['pc']); s_.aq,s_.ay,s_.az=np.array(D['aq']),np.array(D['ay']),np.array(D['az']); s_.nq,s_.ny,s_.nz=len(s_.aq),len(s_.ay),len(s_.az)
        s_.rt=np.array([t for t,r in D['Qr']]); s_.R=np.nan_to_num(np.array([r for t,r in D['Qr']])); C=D['C']; ok=~np.isnan(C); r=np.linalg.lstsq(np.array([[1.*(a==i) for a in range(s_.nS)]+[1.*(b_==t) for b_ in range(s_.nT)] for i,t in zip(*np.where(ok))]),C[ok],rcond=None)[0]; s_.ci,s_.rj=r[:s_.nS],r[s_.nS:]
        s_.rhs=np.r_[D['su'],D['pc'],D['tu'],np.zeros(len(s_.rt))].astype(float); s_.m=len(s_.rhs)
        E=lambda idx,n:(idx[:,None]==np.arange(n)).astype(float).T
        s_.Zc=np.vstack([E(s_.az[:,0],s_.nS),np.zeros((s_.nL,s_.nz)),E(s_.az[:,1],s_.nT),s_.R[:,s_.az[:,0]]*(s_.rt[:,None]==s_.az[:,1])]); s_.zc=s_.ci[s_.az[:,0]]+s_.rj[s_.az[:,1]]; s_.H={}
        s_.T_=(s_.rt[:,None]==s_.ay[:,1]).astype(float)
    def _solve(s_,key,M,c):
        n=M.shape[1]; H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); lp=highspy.HighsLp(); A=__import__('scipy.sparse',fromlist=['x']).csc_matrix(M); lp.num_col_=n; lp.num_row_=s_.m; lp.col_cost_=c; lp.col_lower_=np.zeros(n); lp.col_upper_=np.full(n,1e30); lp.row_lower_=np.full(s_.m,-1e30); lp.row_upper_=s_.rhs; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data; H.passModel(lp)
        if key in s_.H: H.setBasis(s_.H[key])
        H.run(); ok=highspy.HighsModelStatus.kOptimal
        if H.getModelStatus()!=ok: H.clearSolver(); H.run()          # a failed warm start must not be read as a value
        if H.getModelStatus()!=ok: s_.H.pop(key,None); return np.zeros(n),1e9
        s_.H[key]=H.getBasis(); return np.array(H.getSolution().col_value),H.getInfo().objective_function_value
    def stepY(s_,q):      # q: shares per arc i->l
        Qm=np.zeros((s_.nS,s_.nL)); Qm[s_.aq[:,0],s_.aq[:,1]]=q; mix=Qm[:,s_.ay[:,0]]; M=np.vstack([mix,(np.arange(s_.nL)[:,None]==s_.ay[:,0]).astype(float),(np.arange(s_.nT)[:,None]==s_.ay[:,1]).astype(float),(s_.R@mix)*s_.T_]); c=s_.ci@mix+s_.rj[s_.ay[:,1]]
        x,v=s_._solve('Y',np.hstack([M,s_.Zc]),np.r_[c,s_.zc]); y=np.maximum(x[:s_.ny],0); return y,np.maximum(x[s_.ny:],0),v
    def stepF(s_,sh):     # sh: shares per arc l->j
        Sm=np.zeros((s_.nL,s_.nT)); Sm[s_.ay[:,0],s_.ay[:,1]]=sh; I,Lq=s_.aq[:,0],s_.aq[:,1]; mix=Sm[Lq].T; M=np.vstack([(np.arange(s_.nS)[:,None]==I).astype(float),(np.arange(s_.nL)[:,None]==Lq).astype(float),mix,s_.R[:,I]*mix[s_.rt]]); c=s_.ci[I]+Sm[Lq]@s_.rj
        x,v=s_._solve('F',np.hstack([M,s_.Zc]),np.r_[c,s_.zc]); return np.maximum(x[:s_.nq],0),np.maximum(x[s_.nq:],0),v
    def norm(s_,a,lab,old=None):
        t=np.bincount(lab,a,s_.nL); r=np.where(t[lab]>1e-9,a/np.maximum(t[lab],1e-300),old if old is not None else 1./np.bincount(lab,minlength=s_.nL)[lab]); return r
    def run(s_,q,it=40,tol=1e-6):
        v0=1e9
        for k in range(it):
            y,z,v=s_.stepY(q); sh=s_.norm(y,s_.ay[:,0]); F,z,v=s_.stepF(sh); q=s_.norm(F,s_.aq[:,1],q)
            if v0-v<tol*abs(v): break
            v0=v
        y,z,v=s_.stepY(q); return v,q,y,z
if __name__=='__main__':
    t0=time.time(); a=Alt(); N=get(); print('setup %.1fs'%(time.time()-t0)); f=np.load(R+'public/programs/runs/pbs_b5_5.npy'); w=f[:N.nw]; F=np.bincount(N.qi,w,a.nq); q=a.norm(F,a.aq[:,1]); t=time.time(); y,z,v=a.stepY(q); print('Y',v,'%.3fs'%(time.time()-t)); t=time.time(); F2,z,v=a.stepF(a.norm(y,a.ay[:,0])); print('F',v,'%.3fs'%(time.time()-t))
    rng=np.random.default_rng(0)
    for k in range(6):
        t=time.time(); q=np.zeros(a.nq)
        for l in range(a.nL): I=np.where(a.aq[:,1]==l)[0]; q[I]=rng.dirichlet(np.full(len(I),.2))
        r=a.run(q); print(k,'%.3f'%r[0],'%.2fs'%(time.time()-t),flush=True)
