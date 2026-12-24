"""generic low-dimensional global solver. Equality rows are turned into definitions x_j := expr (topological order), leaving few free inputs with finite boxes.
Branch and bound on the inputs with outward-rounded interval arithmetic and forward-mode interval gradients (natural + mean-value bounds, monotonicity shrinking when unconstrained)."""
import sys,time; from nl import *; import numpy as np
INFV=np.inf; dn=lambda a:np.nextafter(a,-INFV); up=lambda a:np.nextafter(a,INFV); dn2=lambda a:dn(dn(a)); up2=lambda a:up(up(a))
class V:                                                  # value interval (N,), gradient interval (d,N) or None for constants
    __slots__=('l','h','gl','gh')
    def __init__(s,l,h,gl=None,gh=None): s.l,s.h,s.gl,s.gh=l,h,gl,gh
def imul(a,b,c,d):
    with np.errstate(invalid='ignore'):
        p=(a*c,a*d,b*c,b*d); p=[np.where(np.isnan(q),0.,q) for q in p]
    return dn(np.minimum(np.minimum(p[0],p[1]),np.minimum(p[2],p[3]))),up(np.maximum(np.maximum(p[0],p[1]),np.maximum(p[2],p[3])))
def add(x,y):
    r=V(dn(x.l+y.l),up(x.h+y.h))
    if x.gl is None: r.gl,r.gh=y.gl,y.gh
    elif y.gl is None: r.gl,r.gh=x.gl,x.gh
    else: r.gl,r.gh=dn(x.gl+y.gl),up(x.gh+y.gh)
    return r
def neg(x): return V(-x.h,-x.l,None if x.gl is None else -x.gh,None if x.gl is None else -x.gl)
def scal(c,x):
    if c==0: return V(np.zeros_like(x.l),np.zeros_like(x.l))
    if c<0: x=neg(x); c=-c
    return V(dn(c*x.l),up(c*x.h),None if x.gl is None else dn(c*x.gl),None if x.gl is None else up(c*x.gh))
def chain(x,l,h,dl,dh):                                    # f(x) with range [l,h], derivative range [dl,dh]
    if x.gl is None: return V(l,h)
    g=imul(x.gl,x.gh,dl[None],dh[None]); return V(l,h,*g)
def mul(x,y):
    l,h=imul(x.l,x.h,y.l,y.h); r=V(l,h); G=None
    for a,b in ((x,y),(y,x)):
        if a.gl is not None: g=imul(a.gl,a.gh,b.l[None],b.h[None]); G=g if G is None else (dn(G[0]+g[0]),up(G[1]+g[1]))
    if G: r.gl,r.gh=G
    return r
def sqr(x):
    a=np.minimum(np.abs(x.l),np.abs(x.h)); a=np.where((x.l<=0)&(x.h>=0),0.,a); b=np.maximum(np.abs(x.l),np.abs(x.h)); return chain(x,np.maximum(dn(a*a),0),up(b*b),2*x.l,2*x.h)
def powi(x,n):
    if n==1: return x
    if n==2: return sqr(x)
    if n%2==0: return sqr(powi(x,n//2))
    l,h=dn2(dn2(x.l**n)),up2(up2(x.h**n)); u=powi(V(x.l,x.h),n-1); return chain(x,l,h,dn2(n*u.l),up2(n*u.h))
def recip(x):
    ok=(x.l>0)|(x.h<0); l=np.where(ok,dn(1/np.where(ok,x.h,1)),-INFV); h=np.where(ok,up(1/np.where(ok,x.l,1)),INFV); q=sqr(V(l,h)); return chain(x,l,h,-q.h,-q.l)
def flog(x):
    a=np.maximum(x.l,1e-300); b=np.maximum(x.h,1e-300); l=np.where(x.l>0,dn2(np.log(a)),-INFV); return chain(x,l,up2(np.log(b)),dn(1/b),np.where(x.l>0,up(1/a),INFV))
def fexp(x): l=np.maximum(dn2(np.exp(x.l)),0);h=up2(np.exp(x.h)); return chain(x,l,h,l,h)
def ftanh(x):
    l=np.maximum(dn2(np.tanh(x.l)),-1);h=np.minimum(up2(np.tanh(x.h)),1); a=np.minimum(np.abs(l),np.abs(h)); a=np.where((l<=0)&(h>=0),0.,a); b=np.maximum(np.abs(l),np.abs(h)); return chain(x,l,h,np.maximum(dn2(1-up(b*b)),0),np.minimum(up2(1-dn(a*a)),1))
def fsqrt(x): l=np.maximum(dn(np.sqrt(np.maximum(x.l,0))),0);h=up(np.sqrt(np.maximum(x.h,0))); return chain(x,l,h,dn(.5/np.maximum(h,1e-300)),np.where(l>0,up(.5/np.maximum(l,1e-300)),INFV))
def has(P,e,j):
    if e[0]=='n': return False
    if e[0]=='v': return e[1]==j or (e[1]>=P.n and has(P,P.ce[e[1]-P.n],j))
    return any(has(P,a,j) for a in e[1:])
def split(P,e,j):
    """e = A*x_j + B with A,B free of x_j (B may be None=0); returns None if e is not affine in x_j in an obvious way"""
    if not has(P,e,j): return None,e
    o=e[0]
    if o=='v': return (('n','1'),None) if e[1]==j else split(P,P.ce[e[1]-P.n],j)
    if o=='neg': r=split(P,e[1],j); return r and tuple(None if q is None else ('neg',q) for q in r)
    if o in '+-':
        A=[];B=[]
        for i,a in enumerate(e[1:]):
            r=split(P,a,j)
            if r is None: return None
            sg=lambda q:('neg',q) if o=='-' and i else q
            if r[0] is not None: A.append(sg(r[0]))
            if r[1] is not None: B.append(sg(r[1]))
        f=lambda L:None if not L else L[0] if len(L)==1 else ('+',*L); return f(A),f(B)
    if o=='*':
        for a,b in ((e[1],e[2]),(e[2],e[1])):
            if not has(P,b,j): r=split(P,a,j); return r and tuple(None if q is None else ('*',b,q) for q in r)
    return None
class Prog:
    def __init__(s,P,free):
        s.P=P; s.free=list(free); known=set(free); s.defs=[]; used=set(); rows=[]
        nlv=[s.vars(P.con[k]) if P.con[k] else set() for k in range(P.m)]; todo=[k for k in range(P.m) if P.cl[k]==P.cu[k]]; ch=True
        while ch:
            ch=False
            for k in list(todo):
                un=[j for j,c in P.J[k].items() if c and j not in known]; un=set(un)|{j for j in nlv[k] if j not in known}
                if len(un)==1:
                    j,=un
                    if j in nlv[k]:                         # solve for a variable that enters the nonlinear part affinely
                        q=split(P,P.con[k],j)
                        if q is None or q[0] is None or P.J[k].get(j): continue
                        s.defs.append((j,k,q)); known.add(j); todo.remove(k); used.add(k); ch=True; continue
                    if not P.J[k].get(j): continue
                    s.defs.append((j,k,P.J[k][j])); known.add(j); todo.remove(k); used.add(k); ch=True
        s.un=[j for j in range(P.n) if j not in known]; s.rest=[k for k in range(P.m) if k not in used]; s.bd=[j for j,_,_ in s.defs if P.lb[j]>-1e300 or P.ub[j]<1e300]
    def vars(s,e):
        o=e[0]
        if o=='n': return set()
        if o=='v': return {e[1]} if e[1]<s.P.n else s.vars(s.P.ce[e[1]-s.P.n])
        return set().union(*[s.vars(a) for a in e[1:]])
    def ev(s,e,X,N):
        o=e[0]
        if o=='n': c=float(e[1]); return V(np.full(N,c),np.full(N,c))
        if o=='v':
            if e[1] not in X: X[e[1]]=s.ev(s.P.ce[e[1]-s.P.n],X,N)
            return X[e[1]]
        if o=='^':
            q=float(e[2][1]) if e[2][0]=='n' else -float(e[2][1][1]); x=s.ev(e[1],X,N)
            if q==int(q) and q>0: return powi(x,int(q))
            if q==int(q): return recip(powi(x,int(-q)))
            return fexp(scal(q,flog(x)))
        if o=='*' :
            for a,b in ((e[1],e[2]),(e[2],e[1])):
                if a[0]=='n': return scal(float(a[1]),s.ev(b,X,N))
            if e[1]==e[2]: return sqr(s.ev(e[1],X,N))
        a=[s.ev(b,X,N) for b in e[1:]]
        if o=='+':
            r=a[0]
            for b in a[1:]: r=add(r,b)
            return r
        if o=='-': return add(a[0],neg(a[1]))
        if o=='*': return mul(a[0],a[1])
        if o=='/': return mul(a[0],recip(a[1]))
        if o=='neg': return neg(a[0])
        return dict(log=flog,exp=fexp,tanh=ftanh,sqrt=fsqrt)[o](a[0])
    def lin(s,g,X,N,r,skip=None):
        for j,c in g.items():
            if c and j!=skip: r=scal(c,X[j]) if r is None else add(r,scal(c,X[j]))
        return r
    def run(s,lo,hi,grad=True,clip=False):
        """lo,hi (N,d) -> objective V, list of (lower-violation V rows) for remaining rows/bounds as (V,cl,cu)"""
        N,d=lo.shape; X={}; s.empty=np.zeros(N,bool)
        for i,j in enumerate(s.free):
            g=np.zeros((d,N)); g[i]=1; X[j]=V(lo[:,i].copy(),hi[:,i].copy(),g if grad else None,g.copy() if grad else None)
        z=lambda:V(np.zeros(N),np.zeros(N))
        for j,k,c in s.defs:
            if isinstance(c,tuple):
                r=s.ev(c[1],X,N) if c[1] is not None else None; r=s.lin(s.P.J[k],X,N,r,j) or z(); b=float(s.P.cl[k]); X[j]=mul(add(V(np.full(N,b),np.full(N,b)),neg(r)),recip(s.ev(c[0],X,N)))
                if clip: q=X[j]; q.l=np.maximum(q.l,float(s.P.lb[j])); q.h=np.minimum(q.h,float(s.P.ub[j])); s.empty|=q.l>q.h; q.h=np.maximum(q.h,q.l)
                continue
            r=s.ev(s.P.con[k],X,N) if s.P.con[k] else None; r=s.lin(s.P.J[k],X,N,r,j) or z(); b=float(s.P.cl[k]); r=add(V(np.full(N,b),np.full(N,b)),neg(r)); X[j]=r if c==1 else scal(1/c,r) if abs(c)==1 else mul(r,V(np.full(N,dn(1/c)),np.full(N,up(1/c))))
            if clip:                                        # natural bound only: points violating the variable's own bounds are infeasible
                q=X[j]; q.l=np.maximum(q.l,float(s.P.lb[j])); q.h=np.minimum(q.h,float(s.P.ub[j])); s.empty|=q.l>q.h; q.h=np.maximum(q.h,q.l)
        ob=s.ev(s.P.obj,X,N) if s.P.obj else None; ob=s.lin(s.P.g,X,N,ob) or z(); R=[]
        for k in s.rest: r=s.ev(s.P.con[k],X,N) if s.P.con[k] else None; R.append((s.lin(s.P.J[k],X,N,r) or z(),float(s.P.cl[k]),float(s.P.cu[k])))
        for j in s.bd: R.append((X[j],float(s.P.lb[j]),float(s.P.ub[j])))
        s.X=X; return ob,R
def tight(o,oc,rad):                                       # intersect natural bound with the mean-value form around the centre
    if o.gl is None: return o.l,o.h
    m=up((np.maximum(np.abs(o.gl),np.abs(o.gh))*rad.T).sum(0)*(1+1e-13)); m=np.where(np.isnan(m),INFV,m); return np.maximum(o.l,dn(oc.l-m)),np.minimum(o.h,up(oc.h+m))
def solve(G,lo,hi,ub,eps,tl,ftol=1e-9,batch=20000,x0=None,log=True):
    """returns proven lower bound (ub-eps if finished), number of nodes; ub is the value of a known point"""
    L=[np.array([lo])];H=[np.array([hi])]; t0=time.time(); n=0; pr=0; w0=np.maximum(np.array(hi)-np.array(lo),1e-300); cur=0
    while L:
        l=L.pop();h=H.pop()
        if len(l)>batch: L.append(l[batch:]);H.append(h[batch:]);l=l[:batch];h=h[:batch]
        n+=len(l); c=(l+h)/2; rad=up(np.maximum(h-c,c-l)); o,R=G.run(l,h); oc,Rc=G.run(c,c,False); a,b=tight(o,oc,rad); keep=~(a>=ub-eps)
        for (r,cl,cu),(rc,_,_) in zip(R,Rc):
            p,q=tight(r,rc,rad); keep&=~((q<cl-ftol)|(p>cu+ftol))
        if not R and o.gl is not None:                      # unconstrained in the inputs: a strictly monotone direction lets us keep only the face
            for i in range(l.shape[1]):
                m=o.gl[i]>0; h[m,i]=l[m,i]; m=o.gh[i]<0; l[m,i]=h[m,i]
        l,h=l[keep],h[keep]
        if len(l):
            w=(h-l)/w0; i=w.argmax(1); r=np.arange(len(l))
            if w.max()<1e-13: return None,n,l[:3]
            m=(l[r,i]+h[r,i])/2; h1=h.copy();h1[r,i]=m; l2=l.copy();l2[r,i]=m; L.append(np.concatenate([l,l2]));H.append(np.concatenate([h1,h]))
        if time.time()-t0>tl: return None,n,(sum(map(len,L)),max((float(((q-p)/w0).max()) for p,q in zip(L,H)),default=0))
    return ub-eps,n,None
def point(P,G,x):
    """evaluate the program at input point x -> full variable vector (midpoints)"""
    x=np.array([x],float); G.run(x,x,False); f=np.zeros(P.n)
    for j,v in G.X.items():
        if j<P.n: f[j]=(v.l[0]+v.h[0])/2
    return f
