"""value when the pools in R may route every path freely (relaxed) and the others keep their composition q"""
from alt import *; import scipy.sparse as sp, itertools
class Rel(Alt):
    def __init__(s_,b='b5'):
        super().__init__(b); s_.N=get(b); N=s_.N; s_.pp=N.py[N.yi]; s_.A=N.A.tocsc()
        s_.PM={l:s_.A[:,np.where(s_.pp==l)[0]] for l in range(s_.nL)}; s_.ZM=s_.A[:,N.nw:]
    def val(s_,q,R,basis=None):
        N=s_.N; cols=[];cost=[]; lab=[]
        for l in range(s_.nL):
            I=np.where(s_.pp==l)[0]
            if l in R: cols.append(s_.PM[l]); cost.append(N.c[I]); lab+=[('w',p) for p in I]
            else:
                Y=np.where(s_.ay[:,0]==l)[0]; B=sp.csc_matrix((q[N.qi[I]],(np.arange(len(I)),N.yi[I]-Y[0])),shape=(len(I),len(Y))); assert (np.diff(Y)==1).all(); cols.append(s_.PM[l]@B); cost.append(B.T@N.c[I]); lab+=[('y',y) for y in Y]
        cols.append(s_.ZM); cost.append(N.c[N.nw:]); M=sp.hstack(cols).tocsc(); M.eliminate_zeros(); c=np.concatenate(cost); n=M.shape[1]
        H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=M.shape[0]; lp.col_cost_=c; lp.col_lower_=np.zeros(n); lp.col_upper_=np.full(n,1e30); lp.row_lower_=np.full(M.shape[0],-1e30); lp.row_upper_=N.u; lp.a_matrix_.start_=M.indptr; lp.a_matrix_.index_=M.indices; lp.a_matrix_.value_=M.data; H.passModel(lp); H.run(); return H.getInfo().objective_function_value
if __name__=='__main__':
    a=Rel(); f=np.load(R+'public/programs/runs/pbs_b5_5.npy'); q=a.norm(np.bincount(a.N.qi,f[:a.N.nw],a.nq),a.aq[:,1]); t0=time.time(); LB=-60696.36119; print('none',a.val(q,())-LB)
    o={l:a.val(q,(l,))-LB for l in range(a.nL)}; print('one relaxed: loss',{l:round(v,2) for l,v in o.items()},'%.1fs'%(time.time()-t0),flush=True)
    al=set(range(a.nL)); o2={l:a.val(q,al-{l})-LB for l in al}; print('all but one relaxed: loss',{l:round(v,2) for l,v in o2.items()},'%.1fs'%(time.time()-t0),flush=True)
    P={}
    for l,m in itertools.combinations(range(a.nL),2):
        if time.time()-t0>75: break
        P[l,m]=a.val(q,(l,m))-LB
    print('best pairs',[(k,round(v,2)) for k,v in sorted(P.items(),key=lambda t:t[1])[:25]],len(P),'%.1fs'%(time.time()-t0))
