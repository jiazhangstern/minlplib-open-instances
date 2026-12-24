"""ngone: polygon by IPOPT from the continuum profile, checked on the original model"""
import sys; sys.path[:0]=['work','.']
from show import *; import numpy as np, casadi as ca, json, time
from ng1 import solve as cont
P=read('ngone'); D=json.load(open('work/ng.json')); ch=D['chain']; mate={int(k):v for k,v in D['mate'].items()}; n=len(ch); ph,rho,v,_,_=cont(40)
def run(shift,ends):
    a=np.linspace(0,np.pi/2,n) if ends else (np.arange(n)+.5)/n*np.pi/2; r=np.sqrt(np.interp(a,ph,rho))*.999; X=ca.SX.sym('x',n); Y=ca.SX.sym('y',n); I,J=np.triu_indices(n,1); I=I.tolist(); J=J.tolist()
    g=X[I]**2+X[J]**2+Y[I]**2+Y[J]**2-X[I]*X[J]-Y[I]*Y[J]; area=ca.sum1(X[:-1]*Y[1:]-X[1:]*Y[:-1]); g2=Y[1:]-Y[:-1]; lb=np.zeros(2*n); ub=np.full(2*n,1.)
    for k,x in enumerate(ch): 
        if P.ub[x]==0: ub[k]=0
        if P.ub[mate[x]]==0: ub[n+k]=0
    S=ca.nlpsol('S','ipopt',{'x':ca.vertcat(X,Y),'f':-area/4,'g':ca.vertcat(g,X**2+Y**2,g2)},{'ipopt.print_level':0,'print_time':0,'ipopt.sb':'yes','ipopt.tol':1e-11,'ipopt.constr_viol_tol':1e-13,'ipopt.bound_relax_factor':0.,'ipopt.max_iter':400,'ipopt.max_cpu_time':50.})
    m=len(I); x0=np.r_[r*np.cos(a),r*np.sin(a)]; r_=S(x0=np.minimum(x0,ub),lbx=lb,ubx=ub,lbg=np.r_[np.full(m+n,-np.inf),np.zeros(n-1)],ubg=np.r_[np.full(m+n,.25-1e-13),np.full(n-1,np.inf)]); x=np.array(r_['x']).ravel(); print(shift,ends,S.stats()['return_status'],float(r_['f']),'fixed at ends',[(k,ub[k],ub[n+k]) for k in (0,n-1)]); return x
best=None
for ends in (True,False):
    x=run(0,ends); full=[0.]*P.n
    for k,c in enumerate(ch): full[c]=max(0.,float(x[k])); full[mate[c]]=max(0.,float(x[n+k]))
    o,v=objective(P,full),violation(P,full); print('  original model: objective',o,'violation %.2e'%v,flush=True)
    if v<=1e-12 and (best is None or o<best): best=o; open('work/sol/ngone.sol','w').write('objvar %.15g\n'%o+''.join('%s %.17g\n'%(P.vn[j],full[j]) for j in range(P.n)))
