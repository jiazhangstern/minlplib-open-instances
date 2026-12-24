"""space960 lower bounds: equilibrium + capacity (plastic) relaxation, integer. f in [-12.5a, 25a]"""
import numpy as np,sys,highspy,time; from scipy import sparse
d=np.load('work/sp.npz'); W,Q,F=d['W'],d['Q'],d['F']; n=960; m=len(F)
h=highspy.Highs(); h.setOptionValue('output_flag',False); inf=highspy.kHighsInf
for i in range(n): h.addVar(1,10); h.changeColCost(i,1.)
for i in range(n): h.addVar(-inf,inf)
for k in range(m): j=np.nonzero(Q[k])[0]; h.addRow(F[k],F[k],len(j),(n+j).astype(np.int32),Q[k,j])
for i in range(n): h.addRow(-inf,0,2,np.array([i,n+i],np.int32),np.array([-25.,1.])); h.addRow(-inf,0,2,np.array([i,n+i],np.int32),np.array([-12.5,-1.]))
h.run(); print('LP',h.getInfo().objective_function_value,flush=True); x=np.array(h.getSolution().col_value); print('a>1:',(x[:n]>1.0001).sum())
for i in range(n): h.changeColIntegrality(i,highspy.HighsVarType.kInteger)
h.setOptionValue('time_limit',float(sys.argv[1])); h.setOptionValue('threads',2); h.run(); I=h.getInfo(); print('MILP',I.objective_function_value,'bound',I.mip_dual_bound,'nodes',I.mip_node_count)
