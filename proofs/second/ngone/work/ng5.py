"""ngone upper bound as an LP in cell averages rho_i and eta=Y^2; every row is a valid cut (integrated over the cell).  python ng5.py m"""
import numpy as np, scipy.sparse as sp, highspy, sys, time
GX,GW=np.polynomial.legendre.leggauss(8)
def cellint(F,lo,h):    # average over the cell
    x=lo[:,None]+h*(GX+1)/2; return (F(x)*GW).sum(1)/2
class LP:
    def __init__(s,m):
        s.m=m; s.h=h=np.pi/2/m; s.lo=np.arange(m)*h; s.hi=s.lo+h; s.H=H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); inf=highspy.kHighsInf; H.setOptionValue('primal_feasibility_tolerance',1e-10); H.setOptionValue('dual_feasibility_tolerance',1e-10)
        for i in range(m): H.addVar(0.,.25); H.changeColCost(i,h/4)
        H.addVar(0.,.25); H.changeObjectiveSense(highspy.ObjSense.kMaximize); s.rows=[]; s.csc=np.r_[np.inf,(1/np.tan(s.lo[1:])-1/np.tan(s.hi[1:]))/h]
        for i in range(1,m): s.add(('h',i,0,0.),[i,m],[1.,-s.csc[i]],0.)
    def add(s,tag,ix,v,b): s.rows.append((tag,ix,v,b)); s.H.addRow(-highspy.kHighsInf,float(b),len(ix),np.array(ix,dtype=np.int32),np.array(v,float))
    def run(s): s.H.run(); x=np.array(s.H.getSolution().col_value); return x[:s.m],x[s.m],s.H.getInfo().objective_function_value
    def cuts(s,rho,eta,tol=1e-9,cap=4000):
        m,h=s.m,s.h; r=np.sqrt(np.maximum(rho,1e-6)); I,J=np.triu_indices(m,1); cs=np.cos((J-I)*h); v=rho[I]+rho[J]-r[I]*r[J]*cs-.25; o=np.flatnonzero(v>tol); o=o[np.argsort(-v[o])][:cap]
        for k in o: i,j=int(I[k]),int(J[k]); q=r[j]/r[i]; s.add(('p',i,j,q),[i,j],[1-.5*q*cs[k],1-.5*cs[k]/q],.25)
        q=np.sqrt(eta)/r; A=cellint(lambda x:(1-np.sin(x)/(2*q[:,None]))/(1-.5*q[:,None]*np.sin(x)),s.lo,h); B=cellint(lambda x:1/(1-.5*q[:,None]*np.sin(x)),s.lo,h); w=rho+eta*A-.25*B; o2=np.flatnonzero((w>tol)&(q<1.9))
        for i in o2: s.add(('t',int(i),0,float(q[i])),[int(i),m],[1.,A[i]],.25*B[i])
        return len(o)+len(o2),max(v.max(),w.max())
def bound(m,tl=50,log=True):
    s=LP(m); t0=time.time(); c0=.3214
    for it in range(400):
        rho,eta,val=s.run(); k,vm=s.cuts(rho,eta); 
        if k==0 or vm<1e-8 or time.time()-t0>tl: break
    if log: print('m',m,'bound %.8f'%val,'Y %.6f'%np.sqrt(eta),'rounds',it+1,'rows',len(s.rows),'max viol %.1e'%vm,'%.0fs'%(time.time()-t0),flush=True)
    return s,rho,eta,val
if __name__=='__main__':
    for m in map(int,sys.argv[1:]): s,rho,eta,val=bound(m)
