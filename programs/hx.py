"""heatexch_gen*: MILP over the linear rows only (nonlinear rows dropped, area variables >=0) = valid lower bound of the model as written"""
from nl import *; import highspy,numpy as np,time
nm=sys.argv[1]; P=read(nm); h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('mip_rel_gap',1e-9); h.setOptionValue('threads',2); h.setOptionValue('time_limit',50.); inf=highspy.kHighsInf; I=set(P.int)
for j in range(P.n): h.addVar(max(P.lb[j],-inf),min(P.ub[j],inf)); h.changeColCost(j,P.g.get(j,0.)); (j in I) and h.changeColIntegrality(j,highspy.HighsVarType.kInteger)
nl=0
for k in range(P.m):
    if P.con[k] and P.con[k][0]!='n': nl+=1; continue
    assert not P.con[k] or float(P.con[k][1])==0
    ix=[j for j,c in P.J[k].items() if c]; h.addRow(max(P.cl[k],-inf),min(P.cu[k],inf),len(ix),np.array(ix,dtype=np.int32),np.array([P.J[k][j] for j in ix],float))
h.writeModel('runs/op/hx_%s.mps'%nm); h.run(); x=np.array(h.getSolution().col_value); inf_=h.getInfo(); print(nm,'nonlinear rows dropped',nl,'of',P.m,'status',h.modelStatusToString(h.getModelStatus()),'MILP value %.9g bound %.9g'%(inf_.objective_function_value,inf_.mip_dual_bound))
c0=ev(P.obj,[0.]*P.n,P) if P.obj else 0.
print('  objective nonlinear part at area 0: %.9g -> lower bound for the model %.9g'%(c0,c0+inf_.mip_dual_bound)); print('  binaries on',[j for j in sorted(I) if x[j]>.5])
for f,q in readsol(nm).items(): y=solx(P,q); print('  listed',f,objective(P,y),'viol %.3g'%violation(P,y))
np.save('runs/op/hx_%s.npy'%nm,x)
