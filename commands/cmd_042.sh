# recorded: ann_compressor_tanh, ann_fermentation_tanh, ann_peaks_tanh
cd . && cat > ivbb.py <<'EOF'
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
                    if j in nlv[k] or not P.J[k].get(j): continue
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
    def run(s,lo,hi,grad=True):
        """lo,hi (N,d) -> objective V, list of (lower-violation V rows) for remaining rows/bounds as (V,cl,cu)"""
        N,d=lo.shape; X={}
        for i,j in enumerate(s.free):
            g=np.zeros((d,N)); g[i]=1; X[j]=V(lo[:,i].copy(),hi[:,i].copy(),g if grad else None,g.copy() if grad else None)
        z=lambda:V(np.zeros(N),np.zeros(N))
        for j,k,c in s.defs:
            r=s.ev(s.P.con[k],X,N) if s.P.con[k] else None; r=s.lin(s.P.J[k],X,N,r,j) or z(); b=float(s.P.cl[k]); r=add(V(np.full(N,b),np.full(N,b)),neg(r)); X[j]=r if c==1 else scal(1/c,r) if abs(c)==1 else mul(r,V(np.full(N,dn(1/c)),np.full(N,up(1/c))))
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
EOF
cat > ann.py <<'EOF'
from ivbb import *; from ledger import rec; from scipy.optimize import minimize
FREE={'ann_fermentation_tanh':[2,4,5],'ann_peaks_tanh':[47,48],'ann_compressor_tanh':[40]}
for nm in sys.argv[2:]:
    P=read(nm); G=Prog(P,FREE[nm]); print(nm,'defined',len(G.defs),'undefined',G.un[:5],'rest rows',len(G.rest),'bounded defs',len(G.bd)); assert not G.un
    lo=[P.lb[j] for j in FREE[nm]];hi=[P.ub[j] for j in FREE[nm]]
    def f(x): return objective(P,point(P,G,np.clip(x,lo,hi)))
    best=None
    for f_,d in readsol(nm).items(): x=np.array(solx(P,d)); best=min(best or (1e99,None),(f(x[FREE[nm]]),tuple(x[FREE[nm]]))); print('  listed point',objective(P,x),'viol %.1e'%violation(P,x),'re-evaluated',best[0])
    x=np.array(best[1])
    if not G.rest and not G.bd:
        for _ in range(3): r=minimize(f,x,method='Nelder-Mead',options=dict(xatol=1e-11,fatol=1e-13,maxiter=600)); x=np.clip(r.x,lo,hi) if r.fun<=f(x) else x
    y=point(P,G,x); print('  my point',objective(P,y),'viol %.1e'%violation(P,y),x); ub=objective(P,y); e=2e-5*abs(ub); t=time.time(); b,n,s=solve(G,lo,hi,ub,e,float(sys.argv[1])); print('  bound',b,'nodes',n,s,'%.0fs'%(time.time()-t))
    if b is not None: r=rec(nm,b,'rigorous','interval branch and bound on the %d network inputs, %d boxes, outward rounding'%(len(lo),n),x=list(y)); print({k:r[k] for k in ('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
perl -e 'alarm 110; exec @ARGV' .venv/bin/python ann.py 30 ann_peaks_tanh ann_fermentation_tanh ann_compressor_tanh 2>&1 | cut -c1-330
