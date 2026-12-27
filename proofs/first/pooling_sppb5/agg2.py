"""agg ranges with dual simplex on presolved-size LP; parts.  agg2.py EPS PART NPART"""
from agg import *
eps,part,npart=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); g=Agg(); t0=time.time(); H=g.lp(); s=H.getSolution(); d=np.array(s.col_dual); 
keep=[k for k in range(g.n) if d[k]<=max(eps,1e-6)*50]     # a column with reduced cost d carries at most eps/d; the rest stays in the LP too
H=g.lp(eps); H.setOptionValue('simplex_strategy',4); H.changeColsCost(g.n,np.arange(g.n,dtype=np.int32),np.zeros(g.n)); R={}
o=sorted(range(g.n),key=lambda k:(g.J[k],k))[part::npart]
for sg in (1,-1):
    for k in o:
        if sg==-1 and d[k]>1e-6 and eps<.01: R[k]=(0.,eps/d[k]); continue
        H.changeColCost(k,float(sg)); H.run(); v=H.getInfo().objective_function_value*sg; ok=H.getModelStatus()==highspy.HighsModelStatus.kOptimal; H.changeColCost(k,0.)
        if not ok: v=0. if sg==1 else 1e9
        R[k]=(v,1e9) if sg==1 else (R.get(k,(0.,0))[0],v)
    print(eps,part,'pass',sg,'%.0fs'%(time.time()-t0),flush=True); pickle.dump(R,open('agr_%g_%d.pkl'%(eps,part),'wb'))
