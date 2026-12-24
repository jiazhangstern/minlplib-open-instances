"""space960 exact MILP: a=1+sum t_k, f=w+sum p_k, p_k=t_k*w, w=W u in [-12.5,25].  python spm2.py SECONDS THREADS [K]"""
import numpy as np,sys,highspy,time; from scipy import sparse
d=np.load('work/sp.npz'); W,Q,F=d['W'],d['Q'],d['F']; n=960; m=len(F); tl=float(sys.argv[1]); th=int(sys.argv[2]); K=int(sys.argv[3]) if len(sys.argv)>3 else 9; lo,hi=-12.5,25.
# vars: u(m) w(n) t(n*K) p(n*K)  ; last t_K has coefficient (10-K): a=1+sum_{k<K} t_k + (10-K) t_K  (relaxed: continuous) when K<9
nv=m+n+2*n*K; iw=lambda e:m+e; it=lambda e,k:m+n+e*K+k; ip=lambda e,k:m+n+n*K+e*K+k; R=[];C=[];V=[];rl=[];ru=[]; r=0
def row(js,vs,l,u):
    global r
    R.extend([r]*len(js)); C.extend(js); V.extend(vs); rl.append(l); ru.append(u); r+=1
co=[1.]*(K-1)+[1. if K==9 else 10.-K]
for e in range(n): j=np.nonzero(abs(W[e])>1e-12)[0]; row(list(j)+[iw(e)],list(W[e,j])+[-1.],0,0)
for q in range(m):
    js,vs=[],[]
    for e in np.nonzero(Q[q])[0]: js.append(iw(e)); vs.append(Q[q,e]); js+=[ip(e,k) for k in range(K)]; vs+=[Q[q,e]*co[k] for k in range(K)]
    row(js,vs,F[q],F[q])
inf=highspy.kHighsInf
for e in range(n):
    for k in range(K):
        row([ip(e,k),it(e,k)],[1,-hi],-inf,0); row([ip(e,k),it(e,k)],[1,-lo],0,inf); row([iw(e),ip(e,k),it(e,k)],[1,-1,hi],-inf,hi); row([iw(e),ip(e,k),it(e,k)],[1,-1,lo],lo,inf)
        if k: row([it(e,k),it(e,k-1)],[1,-1],-inf,0)
A=sparse.csc_matrix((V,(R,C)),shape=(r,nv)); c=np.zeros(nv); lb=np.full(nv,-15.); ub=np.full(nv,15.); lb[m:m+n]=lo; ub[m:m+n]=hi
for e in range(n):
    for k in range(K): c[it(e,k)]=co[k]; lb[it(e,k)]=0; ub[it(e,k)]=1; lb[ip(e,k)]=lo; ub[ip(e,k)]=hi
def model(integ):
    lp=highspy.HighsLp(); lp.num_col_=nv; lp.num_row_=r; lp.col_cost_=c; lp.col_lower_=lb; lp.col_upper_=ub; lp.row_lower_=np.array(rl,float); lp.row_upper_=np.array(ru,float); lp.offset_=float(n); lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data
    if integ: lp.integrality_=[highspy.HighsVarType.kInteger if m+n<=j<m+n+n*K and (K==9 or (j-m-n)%K<K-1) else highspy.HighsVarType.kContinuous for j in range(nv)]
    h=highspy.Highs(); h.setOptionValue("log_file","runs/spm2_%d_%d_%s.log"%(K,int(tl),sys.argv[4] if len(sys.argv)>4 else "0")); h.setOptionValue('output_flag',True); h.setOptionValue('log_to_console',False); h.setOptionValue('threads',th); h.passModel(lp); return h
h=model(False); h.setOptionValue('solver','ipm'); t=time.time(); h.run(); print('LP',h.getInfo().objective_function_value,'%.0fs'%(time.time()-t),flush=True)
h=model(True); h.setOptionValue('random_seed',int(sys.argv[4]) if len(sys.argv)>4 else 0); h.setOptionValue('time_limit',tl); h.run(); I=h.getInfo(); print('MILP K',K,'status',h.getModelStatus(),'primal',I.objective_function_value,'bound',I.mip_dual_bound,'nodes',I.mip_node_count,'%.0fs'%(time.time()-t),flush=True)
