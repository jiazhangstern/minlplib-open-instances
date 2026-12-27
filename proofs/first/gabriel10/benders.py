"""Benders cuts from the component relaxation.  comp(V-objective) : LP over (V,W); a dual y of the rows that contain W gives   sum_j a_j V_j <= rhs   for every V that the component model allows."""
import sys; sys.path[:0]=['../gab','work','.']; from flow import *; from dual import arrays; import time
MPS='g10.mps'
class Comp:
    def __init__(s):
        h=highspy.Highs(); h.setOptionValue('output_flag',False); h.readModel(MPS); s.h=h; s.A,s.c,s.off,s.lo,s.hi,s.l,s.u,sg,s.nm=arrays(h); s.isV=np.array([n[0]=='v' for n in s.nm]); s.vj=np.array([int(n[1:]) if n[0]=='v' else -1 for n in s.nm])
        W=~s.isV; s.rW=np.asarray((abs(s.A[:,W])).sum(1)).ravel()>0; print('component rows',s.rW.sum(),'V columns',s.isV.sum(),'W',W.sum(),flush=True)
        for q,v in (('solver','ipm'),('run_crossover','off'),('threads',1)): h.setOptionValue(q,v)
    def cut(s,y):
        """valid for any y: sum_{rows with W} y_i (A_i V) >= ... ; returns dict a, rhs with a.V <= rhs"""
        y=np.where(s.rW,y,0.); y=np.where((y>0)&~np.isfinite(s.hi),0.,np.where((y<0)&~np.isfinite(s.lo),0.,y)); R=s.A.T@y; up=np.where(y>0,y*np.where(np.isfinite(s.hi),s.hi,0),y*np.where(np.isfinite(s.lo),s.lo,0)).sum()
        w=~s.isV; r=-R[w]; er=(abs(s.A).T@np.abs(y))[w]*4e-15; rhs=up+np.maximum((r+er)*s.u[w],(r-er)*np.maximum(s.l[w],0)).sum(); rhs+=1e-9*(1+abs(rhs)); a=R[s.isV]; m=np.abs(a)>1e-7; lost=(np.abs(a)*(~m)*s.u[s.isV]).sum(); return {int(j):float(v) for j,v in zip(s.vj[s.isV][m],a[m])},float(rhs+lost)      # y'AV V + y'AW W <= up
    def solve(s,cost):
        """max cost.V over the component relaxation; cost dict j->c"""
        c=np.zeros(len(s.c)); pos={j:i for i,j in enumerate(s.vj) if j>=0}
        for j,v in cost.items(): c[pos[j]]=v
        n=len(c); s.h.changeColsCost(n,np.arange(n,dtype=np.int32),c); s.h.clearSolver(); s.h.run(); S=s.h.getSolution(); return np.array(S.col_value),np.array(S.row_dual),s.h.getInfo().objective_function_value
