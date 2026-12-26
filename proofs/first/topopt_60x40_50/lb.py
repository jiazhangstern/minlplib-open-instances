import numpy as np
class R: pass
def lbfgs(fun,x,args=(),maxiter=1000,mem=40,ftol=1e-11,tlim=None):
    """L-BFGS with backtracking and expansion; fun may return a huge value outside its domain"""
    import time; t0=time.time(); f,g=fun(x,*args); S=[];Y=[];rh=[]; it=0; small=0
    for it in range(1,maxiter+1):
        q=g.copy(); al=[]
        for s,y,r in zip(reversed(S),reversed(Y),reversed(rh)): a=r*(s@q); al.append(a); q-=a*y
        if S: q*=(S[-1]@Y[-1])/(Y[-1]@Y[-1])
        else: q*=1e-2/max(1e-12,np.linalg.norm(g))
        for (s,y,r),a in zip(zip(S,Y,rh),reversed(al)): q+=s*(a-r*(y@q))
        d=-q; gd=g@d
        if gd>=0: S=[];Y=[];rh=[]; d=-g; gd=-(g@g)
        t=1.
        for ls in range(40):
            fn,gn=fun(x+t*d,*args)
            if fn<=f+1e-4*t*gd: break
            if fn>1e9: t*=.3
            else: t*=max(.1,min(.5,-gd*t/(2*(fn-f-t*gd)+1e-300)))
        else:
            if S: S=[];Y=[];rh=[]; continue
            break
        s=t*d; y=gn-g; sy=s@y
        if sy>1e-12*np.sqrt((s@s)*(y@y)): S.append(s);Y.append(y);rh.append(1/sy)
        if len(S)>mem: S.pop(0);Y.pop(0);rh.pop(0)
        x=x+s; df=f-fn; f,g=fn,gn; small=small+1 if df<ftol*max(1,abs(f)) else 0
        if small>=8 or (tlim and time.time()-t0>tlim): break
    r=R(); r.x,r.fun,r.nit=x,f,it; return r
