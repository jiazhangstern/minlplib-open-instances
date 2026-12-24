"""pindyck: the model is a function of the 16 prices p_t only.  Interval value/gradient/Hessian of the profit over a box of prices.
If profit is concave over a box holding every feasible price path that could beat the listed point, the listed interior stationary point is the global maximum.
Step 1: box from feasibility (d>=0, td>=0).  Step 2: shrink with the ellipsoid {upper quadratic model >= best}.  Step 3: concavity on the final box."""
from wno import *; import numpy as np,sys
P=read('pindyck'); X=np.array(solx(P,list(readsol('pindyck').values())[0])); ix=P.vn.index; T=16; p0=np.array([X[ix('x%d'%(t+1))] for t in range(T)]); BEST=-objective(P,X)
beta=np.array([-float(P.g[ix('x%d'%(101+t))]) for t in range(T)]); dem=np.array([P.cl[32+t] for t in range(T)]); R0=500.; TD0=18.; S0=6.5; CS0=0.; LN=np.log(1.02)/7
class IV:
    """interval + centre-free gradient (T) and Hessian (T,T) intervals"""
    __slots__=('l','h','gl','gh','Hl','Hh')
    def __init__(s,l,h,gl=None,gh=None,Hl=None,Hh=None): z=np.zeros(T); Z=np.zeros((T,T)); s.l,s.h=l,h; s.gl,s.gh=(z,z) if gl is None else (gl,gh); s.Hl,s.Hh=(Z,Z) if Hl is None else (Hl,Hh)
def im(a,b,c,d): q=(a*c,a*d,b*c,b*d); return np.minimum(np.minimum(q[0],q[1]),np.minimum(q[2],q[3])),np.maximum(np.maximum(q[0],q[1]),np.maximum(q[2],q[3]))
def out(xl,xh,yl,yh): return im(xl[:,None],xh[:,None],yl[None,:],yh[None,:])
def add(*a):          # a = (coef, IV) pairs; plus constants given as floats
    l=h=0.; gl=np.zeros(T);gh=np.zeros(T);Hl=np.zeros((T,T));Hh=np.zeros((T,T))
    for q in a:
        if isinstance(q,float): l+=q;h+=q; continue
        k,x=q
        if k>=0: l+=k*x.l;h+=k*x.h;gl=gl+k*x.gl;gh=gh+k*x.gh;Hl=Hl+k*x.Hl;Hh=Hh+k*x.Hh
        else: l+=k*x.h;h+=k*x.l;gl=gl+k*x.gh;gh=gh+k*x.gl;Hl=Hl+k*x.Hh;Hh=Hh+k*x.Hl
    return IV(l,h,gl,gh,Hl,Hh)
def mul(x,y):
    l,h=im(x.l,x.h,y.l,y.h); a,b=im(x.gl,x.gh,y.l,y.h); c,d=im(y.gl,y.gh,x.l,x.h); Hl,Hh=im(x.Hl,x.Hh,y.l,y.h); q,r=im(y.Hl,y.Hh,x.l,x.h); u,v=out(x.gl,x.gh,y.gl,y.gh); return IV(l,h,a+c,b+d,Hl+q+u+u.T,Hh+r+v+v.T)
def comp(x,fl,fh,d1l,d1h,d2l,d2h):
    gl,gh=im(x.gl,x.gh,d1l,d1h); Hl,Hh=im(x.Hl,x.Hh,d1l,d1h); u,v=out(x.gl,x.gh,x.gl,x.gh); np.fill_diagonal(u,np.where((x.gl<=0)&(x.gh>=0),0,np.minimum(x.gl**2,x.gh**2))); q,r=im(u,v,d2l,d2h); return IV(fl,fh,gl,gh,Hl+q,Hh+r)
def model(lo,hi):
    """returns profit IV, or None if no feasible path in the box"""
    td=IV(TD0,TD0); s=IV(S0,S0); cs=IV(CS0,CS0); r=IV(R0,R0); J=IV(0.,0.); rng=[]
    for t in range(T):
        e=np.eye(T)[t]; p=IV(lo[t],hi[t],e,e.copy()); td=add((.87,td),(-.13,p),float(dem[t])); td.l=max(td.l,0.)
        A=add((1.,cs),(.75,s)); B=add((.1,p),1.1)            # cs_new = A + B*phi(cs_new)
        def fx(a,b):
            y=a+b
            for _ in range(60): y=y-(y-a-b*np.exp(-LN*y))/(1+b*LN*np.exp(-LN*y))
            return y
        cl,ch=fx(A.l,B.l),fx(A.h,B.h); ph=(np.exp(-LN*ch),np.exp(-LN*cl)); den=(1+B.l*LN*ph[0],1+B.h*LN*ph[1]); il,ih=1/den[1],1/den[0]
        # g'=(A'+B'phi)/(1+B LN phi)
        a,b=im(B.gl,B.gh,*ph); gl,gh=im(A.gl+a,A.gh+b,il,ih)
        u,v=out(B.gl,B.gh,gl,gh); u,v=im(u,v,-LN*ph[1],-LN*ph[0]); w,z=out(gl,gh,gl,gh); np.fill_diagonal(w,np.where((gl<=0)&(gh>=0),0,np.minimum(gl**2,gh**2))); w,z=im(w,z,B.l*LN*LN*ph[0],B.h*LN*LN*ph[1]); Hl,Hh=im(A.Hl+u+u.T+w,A.Hh+v+v.T+z,il,ih)
        cs1=IV(cl,ch,gl,gh,Hl,Hh)
        phi=comp(cs1,ph[0],ph[1],-LN*ph[1],-LN*ph[0],LN*LN*ph[0],LN*LN*ph[1]); s=add((.75,s),(1.,mul(B,phi))); s.h=min(s.h,td.h); cs1.h=min(cs1.h,cs.h+s.h); cs=cs1
        d=add((1.,td),(-1.,s)); 
        if d.h<0 or td.h<0: return None
        d.l=max(d.l,0.); r=add((1.,r),(-1.,d)); ir=comp(r,1/r.h,1/r.l,-1/r.l**2,-1/r.h**2,2/r.h**3,2/r.l**3) if r.l>0 else None
        J=add((1.,J),(float(beta[t]),mul(d,add((1.,p),(-250.,ir))))); rng.append((td.l,td.h,s.l,s.h,cs.l,cs.h,r.l,r.h))
    return J,rng
def f(p):
    td,s,cs,r,J=TD0,S0,CS0,R0,0.
    for t in range(T):
        td=.87*td-.13*p[t]+dem[t]; a=cs+.75*s; b=1.1+.1*p[t]; y=a+b
        for _ in range(60): y=y-(y-a-b*np.exp(-LN*y))/(1+b*LN*np.exp(-LN*y))
        s=.75*s+b*np.exp(-LN*y); cs=y; d=td-s; r-=d; J+=beta[t]*d*(p[t]-250/r)
    return J
if __name__=='__main__':
    print('own formula at listed prices',f(p0),'listed profit',BEST)
    # step 1: td<=max path at p=0; d>=0 gives an upper limit on p_t with the least supply
    lo=np.zeros(T); tdm=TD0; hi=np.zeros(T); sm=S0; csmax=0.
    # weakest limits: td largest (all earlier prices 0); supply smallest s>= .75 s_prev + 1.1 phi(cs max)
    tds=[]; td=TD0
    for t in range(T): td=.87*td+dem[t]; tds.append(td)
    csM=np.cumsum(tds); sprev=S0
    for t in range(T): ph=np.exp(-LN*csM[t]); hi[t]=(tds[t]-.75*sprev-1.1*ph)/(.13+.1*ph); sprev=.75*sprev+1.1*ph
    print('first price limits',np.round(hi,1))
    for it in range(40):
        c=np.clip(p0,lo,hi); J,rng=model(lo,hi); Jc,_=model(p0,p0); g=.5*(Jc.gl+Jc.gh); M=.5*(J.Hl+J.Hh); Rd=.5*(J.Hh-J.Hl); M=.5*(M+M.T); w=hi-lo; D=np.diag((Rd@w)/w); U=M+D; ev=np.linalg.eigvalsh(U)[-1]
        # upper model centred at p0 (inside the box): f(p) <= f(p0)+g'(p-p0)+1/2 (p-p0)'U(p-p0)
        print('it',it,'largest eigenvalue of the upper Hessian %.4f'%ev,'widths %.3f..%.3f'%(w.min(),w.max()),'gradient norm at listed %.1e'%np.linalg.norm(g))
        if ev>=0: print('not concave on this box yet'); break
        ub=.5*g@np.linalg.solve(-U,g); print('   concave on the box: maximum exceeds the listed profit by at most %.2e'%ub); break
