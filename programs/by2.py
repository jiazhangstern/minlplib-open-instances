"""bayes2 reduced: E_i=sum_k a_ik x_k, v_i=o_i/E_i (only where o_i>0), g_k=sum_i a_ik(1-v_i); minimise sum_k |x_k g_k|.  Scaled: G=1e3*g, S=1e4*s.  usage: by2.py name cutoff(or 0) seconds seed"""
import sys; from by import *; from pyscipopt import Model,quicksum
nm=sys.argv[1]; cut=float(sys.argv[2]); tl=float(sys.argv[3]); seed=int(sys.argv[4]); P,X,own,lin=load(nm)
A=np.zeros((10,10)); mem={}
for pv,(k,d,w) in own.items(): i=int(np.nonzero(d)[0][0]); A[i]=d; mem[pv]=(i,k)
o=np.zeros(10); c=np.zeros(10); cons=[]
for r in lin:
    J={j:float(q) for j,q in P.J[r].items() if q}; xs=[j for j in J if j<10]; ps=[j for j in J if j in mem]
    if ps or (len(xs)==1 and any(j>=66 for j in J)):
        assert len(xs)==1; k=xs[0]; c[k]=J[k]; sl=[j for j in J if j>=66]; assert sorted(J[j] for j in sl)==[-1,1] and len(J)==1+len(ps)+2 and P.cl[r]==P.cu[r]==0
        for j in ps: i,kk=mem[j]; assert kk==k and (o[i]==0 or o[i]==-J[j]); o[i]=-J[j]
    elif 65 in J: assert P.lb[65]==0 and P.ub[65]==np.inf
    else: assert len(xs)==len(J); cons.append(([J.get(j,0.) for j in range(10)],P.cl[r],P.cu[r]))
print(nm,'obs',o,'c = column sums, largest difference %.1e'%abs(c-A.sum(0)).max(),'linear constraints',len(cons))
def f(x): E=A@x; v=np.where(o>0,o/np.maximum(E,1e-300),0); return float(abs(x*(A.T@(1-v))).sum())
print('listed value',objective(P,X),'recomputed from x alone',f(X[:10]))
if __name__=='__main__' and tl>0:
    m=Model(); x=[m.addVar(lb=0,ub=float(P.ub[k]),name='x%d'%k) for k in range(10)]; I=[i for i in range(10) if o[i]>0]
    for a,l,u in cons:
        e=quicksum(a[j]*x[j] for j in range(10) if a[j])
        if l==u: m.addCons(e==l)
        else:
            if np.isfinite(l): m.addCons(e>=l)
            if np.isfinite(u): m.addCons(e<=u)
    v={}
    for i in I: E=m.addVar(lb=0,ub=None,name='E%d'%i); m.addCons(E==quicksum(A[i,k]*x[k] for k in range(10) if A[i,k])); v[i]=m.addVar(lb=0,ub=None,name='v%d'%i); m.addCons(v[i]*E==float(o[i]))
    S=[]
    for k in range(10): G=m.addVar(lb=None,ub=None,name='G%d'%k); m.addCons(G==1e3*(float(A[:,k].sum())-quicksum(A[i,k]*v[i] for i in I if A[i,k]))); s_=m.addVar(lb=0,ub=1e4*1000,name='S%d'%k); m.addCons(s_>=10*x[k]*G); m.addCons(s_>=-10*x[k]*G); S.append(s_)
    m.setObjective(quicksum(S)); 
    if cut: m.setObjlimit(cut*1e4)
    m.setParam('limits/time',tl); m.setParam('randomization/randomseedshift',seed); m.setParam('numerics/feastol',1e-9); m.setParam('numerics/dualfeastol',1e-9); m.setParam('display/freq',20000); m.optimize()
    print('RESULT',nm,m.getStatus(),'bound',m.getDualbound()/1e4,'cutoff',cut,'nodes',m.getNNodes()); 
    if m.getNSols(): x_=np.array([m.getVal(q) for q in x]); print('best x',x_.tolist(),'value recomputed',f(x_))
