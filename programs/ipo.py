"""local NLP solves (Ipopt via CasADi) on any .nl model; integers can be fixed"""
from nl import *
import casadi as ca
def build(P):
    x=ca.SX.sym('x',P.n); ce={}
    def cv(e):
        o=e[0]
        if o=='n': return ca.SX(float(e[1]))
        if o=='v':
            if e[1]<P.n: return x[e[1]]
            if e[1] not in ce: ce[e[1]]=cv(P.ce[e[1]-P.n])
            return ce[e[1]]
        a=[cv(b) for b in e[1:]]
        if o=='+': r=a[0]; [r:=r+b for b in a[1:]]; return r
        if o=='-': return a[0]-a[1]
        if o=='*': return a[0]*a[1]
        if o=='/': return a[0]/a[1]
        if o=='^':
            q=float(e[2][1]) if e[2][0]=='n' else None
            if q==2: return a[0]*a[0]
            return a[0]**(int(q) if q is not None and q==int(q) else a[1])
        if o=='neg': return -a[0]
        if o in('min','max'): r=a[0]; [r:=(ca.fmin if o=='min' else ca.fmax)(r,b) for b in a[1:]]; return r
        return getattr(ca,{'abs':'fabs'}.get(o,o))(a[0])
    f=(cv(P.obj) if P.obj else ca.SX(0))+sum((c*x[j] for j,c in P.g.items()),ca.SX(0))
    g=[(cv(P.con[k]) if P.con[k] else ca.SX(0))+sum((c*x[j] for j,c in P.J[k].items()),ca.SX(0)) for k in range(P.m)]
    return x,(f if P.sense=='min' else -f),ca.vertcat(*g) if g else ca.SX(0,1)
class Loc:
    def __init__(s,P,tol=1e-10,it=1000,cpu=60):
        s.P=P; x,f,g=build(P)
        s.S=ca.nlpsol('S','ipopt',dict(x=x,f=f,g=g),{'print_time':0,'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.tol':tol,'ipopt.max_iter':it,'ipopt.max_cpu_time':cpu,'ipopt.honor_original_bounds':'yes','ipopt.bound_relax_factor':0.0})
    def __call__(s,x0,fix={}):
        l,h=np.array(s.P.lb,float),np.array(s.P.ub,float)
        for j,v in fix.items(): l[j]=h[j]=v
        r=s.S(x0=x0,lbx=l,ubx=h,lbg=s.P.cl,ubg=s.P.cu); x=np.array(r['x']).ravel()
        for j,v in fix.items(): x[j]=v
        return x,objective(s.P,x),violation(s.P,x),s.S.stats()['return_status']
