"""aggregated relaxation: f[i,j] pooled flow (any pool path exists), z[i,j] direct flow; no pool rows.  ranges over solutions with loss<=EPS"""
from alt import *; import scipy.sparse as sp
LB=-60696.361190443815
class Agg:
    def __init__(s,b='b5'):
        a=s.a=Alt(b); D=a.D; N=get(b); s.fp=sorted({(int(D['src'][p]),int(D['ter'][p])) for p in range(N.nw)}); s.zp=[tuple(map(int,t)) for t in a.az]; s.P=s.fp+s.zp; n=s.n=len(s.P); I=np.array([p[0] for p in s.P]); J=np.array([p[1] for p in s.P]); s.I,s.J=I,J; s.nf=len(s.fp)
        s.c=a.ci[I]+a.rj[J]; s.M=sp.csc_matrix(np.vstack([(np.arange(a.nS)[:,None]==I),(np.arange(a.nT)[:,None]==J),a.R[:,I]*(a.rt[:,None]==J)]).astype(float)); s.u=np.r_[D['su'],D['tu'],np.zeros(len(a.rt))].astype(float)
    def lp(s,eps=None):
        H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); M=s.M if eps is None else sp.vstack([s.M,sp.csr_matrix(s.c[None,:])]).tocsc(); lp=highspy.HighsLp(); lp.num_col_=s.n; lp.num_row_=M.shape[0]; lp.col_cost_=s.c; lp.col_lower_=np.zeros(s.n); lp.col_upper_=np.full(s.n,1e30); lp.row_lower_=np.full(M.shape[0],-1e30); lp.row_upper_=s.u if eps is None else np.r_[s.u,LB+eps]; lp.a_matrix_.start_=M.indptr; lp.a_matrix_.index_=M.indices; lp.a_matrix_.value_=M.data; H.passModel(lp); H.run(); return H
    def ranges(s,eps,which=None):
        H=s.lp(eps); H.changeColsCost(s.n,np.arange(s.n,dtype=np.int32),np.zeros(s.n)); R={}
        for k in (range(s.n) if which is None else which):
            H.changeColCost(k,1.); H.changeObjectiveSense(highspy.ObjSense.kMinimize); H.run(); lo=H.getInfo().objective_function_value; H.changeObjectiveSense(highspy.ObjSense.kMaximize); H.run(); hi=H.getInfo().objective_function_value; H.changeColCost(k,0.); R[k]=(lo,hi)
        return R
if __name__=='__main__':
    t0=time.time(); g=Agg(); H=g.lp(); print('value',H.getInfo().objective_function_value,'cols',g.n,'pooled',g.nf,'%.2fs'%(time.time()-t0)); eps=float(sys.argv[1]); R=g.ranges(eps); print('ranges %.1fs'%(time.time()-t0)); pickle.dump(R,open('agg_%g.pkl'%eps,'wb'))
    for t in range(g.a.nT):
        L=[(k,R[k]) for k in range(g.n) if g.J[k]==t and R[k][1]>.02]; print('t%d (%d) pooled:'%(t,g.a.D['tu'][t]),' '.join('s%d[%.2f,%.2f]'%(g.I[k],*r) for k,r in L if k<g.nf),'| direct:',' '.join('s%d[%.2f,%.2f]'%(g.I[k],*r) for k,r in L if k>=g.nf))
