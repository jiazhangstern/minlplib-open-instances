"""local KKT multipliers at the listed point and curvature sign of every nonlinear row times its multiplier"""
from wno import *; import casadi as ca,sys,collections,re,time
def build(P):
    z=ca.SX.sym('z',P.n)
    def cv(e):
        o=e[0]
        if o=='n': return float(e[1])
        if o=='v': return z[e[1]]
        a=[cv(b) for b in e[1:]]
        if o=='+': return sum(a)
        if o=='-': return a[0]-a[1]
        if o=='neg': return -a[0]
        if o=='*':
            r=a[0]
            for b in a[1:]: r=r*b
            return r
        if o=='/': return a[0]/a[1]
        if o=='^': return a[0]**a[1]
        if o in('exp','log','sqrt','tanh','sin','cos','abs'): return {'exp':ca.exp,'log':ca.log,'sqrt':ca.sqrt,'tanh':ca.tanh,'sin':ca.sin,'cos':ca.cos,'abs':ca.fabs}[o](a[0])
        raise ValueError(o)
    g=[sum(float(c)*z[j] for j,c in P.J[k].items() if c)+(cv(P.con[k]) if P.con[k] else 0) for k in range(P.m)]; og=(P.g.items() if isinstance(P.g,dict) else enumerate(P.g)); f=sum(float(c)*z[j] for j,c in og if c)+(cv(P.obj) if P.obj else 0)
    return z,f,g,cv
def solve(P,x0,it=300):
    z,f,g,cv=build(P); sg=1 if P.sense=='min' else -1; sc=1/max(1,abs(objective(P,x0))/100); S=ca.nlpsol('S','ipopt',dict(x=z,f=sg*sc*f,g=ca.vertcat(*g)),{'print_time':0,'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.max_iter':it,'ipopt.tol':1e-10,'ipopt.warm_start_init_point':'yes','ipopt.mu_init':1e-5,'ipopt.bound_relax_factor':0,'ipopt.max_cpu_time':80})
    r=S(x0=x0,lbx=P.lb,ubx=P.ub,lbg=P.cl,ubg=P.cu); return np.array(r['x']).ravel(),np.array(r['lam_g']).ravel()/sc,np.array(r['lam_x']).ravel()/sc,float(r['f'])/sc*sg,S.stats()['return_status']
if __name__=='__main__':
    nm=sys.argv[1]; P=read(nm); xs=[solx(P,z) for z in readsol(nm).values()]; X=min(xs,key=lambda x:objective(P,x)*(1 if P.sense=='min' else -1)); t0=time.time(); x,l,lx,f,st=solve(P,X); print(nm,st,'value',f,'listed',objective(P,X),'viol %.1e'%violation(P,x),'%.0fs'%(time.time()-t0)); np.savez('runs/kkt_%s.npz'%nm,x=x,l=l,lx=lx)
    pat=collections.OrderedDict()
    for k in range(P.m):
        if P.con[k] and P.con[k][0]!='n': pat.setdefault(re.sub(r'[-\d.e]+','#',str(s(P.con[k])))[:200],[]).append(k)
    for p,ks in pat.items(): print(len(ks),'rows e.g.',ks[0],str(s(P.con[ks[0]]))[:300],'| multipliers min %.3g max %.3g'%(min(l[k] for k in ks),max(l[k] for k in ks)))
