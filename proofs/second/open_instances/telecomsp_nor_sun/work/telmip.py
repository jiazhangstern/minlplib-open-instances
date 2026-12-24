"""restricted path-pair MIP. python telmip.py SECONDS THREADS MINCOUNT SEED startfiles..."""
import sys,time; import numpy as np, highspy
from scipy import sparse
tl,thr,mc,seed=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); L=open('work/tel.txt').read().split('\n'); K=156; c=np.array([float(l.split()[3]) for l in L[1:103]]); d=[int(l.split()[2])//2 for l in L[103:103+K]]
cols={}
for l in open('work/tel_cols.txt'):
    v=[int(t) for t in l.split()]; w=v[3:3+v[2]]; b=v[4+v[2]:]
    if v[1]>=mc: cols[v[0],tuple(w),tuple(b)]=v[1]
best=None
for fn in sys.argv[5:]:
    R=[[int(t) for t in l.split()][1:] for l in open(fn)]; sol=[(k,tuple(R[2*k]),tuple(R[2*k+1])) for k in range(K)]
    for s in sol: cols[s]=1
    r=np.zeros((102,51)); W=0
    for k,w,b in sol:
        W+=d[k]*c[list(w)].sum()
        for a in b:
            for e in w:
                if e<51: r[a,e]+=d[k]
    v=W+c@r.max(1); print(fn,v)
    if best is None or v<best[0]: best=(v,sol,r.max(1))
J=list(cols); n=len(J); r,cc,v=[],[],[]; row={}
for j,(k,w,b) in enumerate(J):
    r.append(k); cc.append(j); v.append(1.)
    for a in b:
        for e in w:
            if e<51: i=row.setdefault((a,e),K+len(row)); r.append(i); cc.append(j); v.append(float(d[k]))
for (a,e),i in row.items(): r.append(i); cc.append(n+a); v.append(-1.)
m=K+len(row); A=sparse.csc_matrix((v,(r,cc)),shape=(m,n+102)); H=highspy.Highs(); lp=highspy.HighsLp(); lp.num_col_=n+102; lp.num_row_=m; lp.col_cost_=np.r_[[d[k]*c[list(w)].sum() for k,w,b in J],c]; lp.col_lower_=np.zeros(n+102); lp.col_upper_=np.r_[np.ones(n),np.full(102,1e5)]; lp.row_lower_=np.r_[np.ones(K),np.full(m-K,-highspy.kHighsInf)]; lp.row_upper_=np.r_[np.ones(K),np.zeros(m-K)]
lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data; lp.integrality_=[highspy.HighsVarType.kInteger]*n+[highspy.HighsVarType.kContinuous]*102
H.setOptionValue('log_file','runs/telmip_%d.log'%seed); H.setOptionValue('output_flag',True); H.setOptionValue('log_to_console',False); H.passModel(lp); H.setOptionValue('threads',thr); H.setOptionValue('time_limit',tl); H.setOptionValue('random_seed',seed); H.setOptionValue('mip_heuristic_effort',.4); H.setOptionValue('mip_rel_gap',1e-5)
if best:
    x=np.zeros(n+102); ix={q:j for j,q in enumerate(J)}
    for q in best[1]: x[ix[q]]=1
    x[n:]=best[2]; s=highspy.HighsSolution(); s.col_value=x.tolist(); H.setSolution(s)
print('cols',n,'rows',m,flush=True); H.run(); I=H.getInfo(); x=np.array(H.getSolution().col_value); print('restricted MIP',H.modelStatusToString(H.getModelStatus()),'value',I.objective_function_value,'its bound (restricted only)',I.mip_dual_bound,'nodes',I.mip_node_count)
S=[None]*K
for j in range(n):
    if x[j]>.5: S[J[j][0]]=J[j]
with open('work/tel_mip_%d.txt'%seed,'w') as h:
    for k,w,b in S: h.write('%d %s\n%d %s\n'%(len(w),' '.join(map(str,w)),len(b),' '.join(map(str,b))))
