# recorded: ex6_2_11
cd . && cat > ivbb2.py <<'EOF'
"""second-order version of ivbb: value, gradient and Hessian intervals (forward mode). Node bound = best of natural, mean-value and
quadratic form  f(c)+sum_i[g_i r_i w_i + mu/2 w_i^2], |w_i|<=1, with H_scaled >= mu I or >= diag(mu_i) (Gershgorin) over the box."""
from ivbb import *; import ivbb as I1
class W:
    __slots__=('l','h','gl','gh','hl','hh')
    def __init__(s,l,h,gl=None,gh=None,hl=None,hh=None): s.l,s.h,s.gl,s.gh,s.hl,s.hh=l,h,gl,gh,hl,hh
PI={}
def pairs(d):
    if d not in PI: PI[d]=np.array([(i,j) for i in range(d) for j in range(i,d)]).T
    return PI[d]
def ia(a,b): return dn(a[0]+b[0]),up(a[1]+b[1])
def add(x,y):
    r=W(dn(x.l+y.l),up(x.h+y.h))
    for a,b in (('gl','gh'),('hl','hh')):
        p,q=getattr(x,a),getattr(y,a)
        if p is None: setattr(r,a,q);setattr(r,b,getattr(y,b))
        elif q is None: setattr(r,a,p);setattr(r,b,getattr(x,b))
        else: setattr(r,a,dn(p+q));setattr(r,b,up(getattr(x,b)+getattr(y,b)))
    return r
nn=lambda a:None if a is None else -a
def neg(x): return W(-x.h,-x.l,nn(x.gh),nn(x.gl),nn(x.hh),nn(x.hl))
def scal(c,x):
    if c==0: return W(np.zeros_like(x.l),np.zeros_like(x.l))
    if c<0: x=neg(x);c=-c
    f=lambda a,o:None if a is None else o(c*a)
    return W(dn(c*x.l),up(c*x.h),f(x.gl,dn),f(x.gh,up),f(x.hl,dn),f(x.hh,up))
def outer(x,y,sym):                                          # gx_i gy_j (+ gy_i gx_j if sym) on pairs
    i,j=pairs(len(x.gl)); a=imul(x.gl[i],x.gh[i],y.gl[j],y.gh[j])
    if not sym:
        l,h=a; m=i==j; l[m]=np.maximum(l[m],0); return l,h        # x is y: diagonal entries are squares
    return ia(a,imul(y.gl[i],y.gh[i],x.gl[j],x.gh[j]))
def chain(x,l,h,d1,d2):
    if x.gl is None: return W(l,h)
    g=imul(x.gl,x.gh,d1[0][None],d1[1][None]); q=outer(x,x,False); H=imul(q[0],q[1],d2[0][None],d2[1][None])
    if x.hl is not None: H=ia(H,imul(x.hl,x.hh,d1[0][None],d1[1][None]))
    return W(l,h,*g,*H)
def mul(x,y):
    r=W(*imul(x.l,x.h,y.l,y.h)); G=H=None
    for a,b in ((x,y),(y,x)):
        if a.gl is not None: g=imul(a.gl,a.gh,b.l[None],b.h[None]); G=g if G is None else ia(G,g)
        if a.hl is not None: g=imul(a.hl,a.hh,b.l[None],b.h[None]); H=g if H is None else ia(H,g)
    if x.gl is not None and y.gl is not None: g=outer(x,y,True); H=g if H is None else ia(H,g)
    if G: r.gl,r.gh=G
    if H: r.hl,r.hh=H
    return r
def lift1(f):                                                # reuse the first-order routines for value and first derivative by seeding a unit gradient
    def F(x):
        o=np.ones((1,)+x.l.shape); r=f(V(x.l,x.h,o,o)); return r.l,r.h,(r.gl[0],r.gh[0])
    return F
vs,vr,vl,ve,vt,vq=map(lift1,(I1.sqr,I1.recip,I1.flog,I1.fexp,I1.ftanh,I1.fsqrt)); two=lambda x:(np.full_like(x.l,2.),np.full_like(x.l,2.))
def sqr(x): l,h,d=vs(x); return chain(x,l,h,d,two(x))
def recip(x): l,h,d=vr(x); q=imul(*imul(l,h,l,h),l,h); return chain(x,l,h,d,(dn(2*q[0]),up(2*q[1])))
def flog(x): l,h,d=vl(x); q=I1.sqr(V(*d)); return chain(x,l,h,d,(-q.h,-q.l))
def fexp(x): l,h,d=ve(x); return chain(x,l,h,d,d)
def ftanh(x): l,h,d=vt(x); q=imul(l,h,*d); return chain(x,l,h,d,(dn(-2*q[1]),up(-2*q[0])))
def fsqrt(x):
    l,h,d=vq(x); q=imul(*imul(*d,*d),*d); return chain(x,l,h,d,(dn(-2*q[1]),up(-2*q[0])))            # (sqrt)''=-1/(4x^{3/2})=-2 (f')^3
def powi(x,n):
    if n==1: return x
    if n==2: return sqr(x)
    r=I1.powi(V(x.l,x.h),n); u=I1.powi(V(x.l,x.h),n-1); w=I1.powi(V(x.l,x.h),n-2); return chain(x,r.l,r.h,(dn(n*u.l),up(n*u.h)),(dn(n*(n-1)*w.l),up(n*(n-1)*w.h)))
OPS=dict(V=W,add=add,neg=neg,scal=scal,mul=mul,sqr=sqr,recip=recip,flog=flog,fexp=fexp,ftanh=ftanh,fsqrt=fsqrt,powi=powi)
class second:                                                # context manager: run Prog with second-order arithmetic
    def __enter__(s): s.o={k:getattr(I1,k) for k in OPS}; [setattr(I1,k,v) for k,v in OPS.items()]
    def __exit__(s,*a): [setattr(I1,k,v) for k,v in s.o.items()]
def quad(o,oc,l,h,c):
    """valid lower bound of o on the box from centre value/gradient (oc) and the Hessian interval (o)"""
    if o.hl is None or oc.gl is None: return np.full(len(c),-INFV)
    d=c.shape[1]; N=len(c); r=up(np.maximum(h-c,c-l)).T; i,j=pairs(d)
    with np.errstate(invalid='ignore',over='ignore'):
        A=np.maximum(np.abs(o.hl),np.abs(o.hh))*r[i]*r[j]; mid=(o.hl+o.hh)/2*r[i]*r[j]; rad=(o.hh-o.hl)/2*r[i]*r[j]*(1+1e-12)+1e-300; ok=np.isfinite(A).all(0)&np.isfinite(rad).all(0)
        g=np.maximum(np.abs(oc.gl),np.abs(oc.gh))*r*(1+1e-14)
        M=np.zeros((N,d,d)); R=np.zeros((N,d)); G=np.zeros((N,d)); k=np.where(ok,1,0)
        for q,(a,b) in enumerate(zip(i,j)):
            M[:,a,b]=M[:,b,a]=np.where(ok,mid[q],0); R[:,a]+=np.where(ok,rad[q],0); G[:,a]+=0 if a==b else np.where(ok,A[q],0)
            if a!=b: R[:,b]+=np.where(ok,rad[q],0); G[:,b]+=np.where(ok,A[q],0)
        ev=np.linalg.eigvalsh(M)[:,0]; mu=ev-R.max(1)-1e-13*np.abs(M).sum((1,2)); dg=np.zeros((N,d)); 
        for q,(a,b) in enumerate(zip(i,j)):
            if a==b: dg[:,a]=np.where(ok,(o.hl[q]*r[a]*r[a])*(1-1e-14*np.sign(o.hl[q])),0)-G[:,a]*(1+1e-13)
        best=np.full(N,-INFV)
        for m in (np.repeat(mu[:,None],d,1),dg):
            m=m.T; s=np.where((m>0)&(g<m),-g*g/(2*np.where(m>0,m,1)),-g+m/2); best=np.maximum(best,s.sum(0)-1e-13*np.abs(s).sum(0)-1e-14*g.sum(0))
    b=dn(oc.l+best); return np.where(ok&np.isfinite(b),b,-INFV)
def solve2(G,lo,hi,thr,tl,ftol=1e-9,batch=8000,wmin=1e-13):
    """proves objective >= thr on the whole box (subject to the remaining rows). returns ok,nodes,info"""
    L=[np.array([lo],float)];H=[np.array([hi],float)]; t0=time.time(); n=0; w0=np.maximum(np.array(hi,float)-np.array(lo,float),1e-300)
    with second():
        while L:
            l=L.pop();h=H.pop()
            if len(l)>batch: L.append(l[batch:]);H.append(h[batch:]);l=l[:batch];h=h[:batch]
            n+=len(l); c=(l+h)/2; rad=up(np.maximum(h-c,c-l)); o,R=G.run(l,h); oc,Rc=G.run(c,c,True); a,b=tight(o,oc,rad); a=np.maximum(a,quad(o,oc,l,h,c)); a=np.where(np.isnan(a),-INFV,a); keep=~(a>=thr)
            for (r,cl,cu),(rc,_,_) in zip(R,Rc): p,q=tight(r,rc,rad); keep&=~((q<cl-ftol)|(p>cu+ftol))
            l,h=l[keep],h[keep]
            if len(l):
                w=(h-l)/w0; i=w.argmax(1); r=np.arange(len(l))
                if w.max()<wmin: return False,n,('stuck',l[0],h[0])
                m=(l[r,i]+h[r,i])/2; h1=h.copy();h1[r,i]=m; l2=l.copy();l2[r,i]=m; L.append(np.concatenate([l,l2]));H.append(np.concatenate([h1,h]))
            if time.time()-t0>tl: return False,n,('time',sum(map(len,L)),L[-1][:2].tolist())
    return True,n,None
EOF
cat > gibbs.py <<'EOF'
from ivbb2 import *; from ledger import rec; import copy
nm=sys.argv[1]; tl=float(sys.argv[2])
if nm=='ex6_2_11':
    P=read(nm); G=Prog(P,[0,1]); x=min((solx(P,d) for d in readsol(nm).values()),key=lambda x:objective(P,x)); ub=-2.6724077702442e-06; thr=ub-5e-5*abs(ub); ok,n,s=solve2(G,[1e-6,1e-6],[1,1],thr,tl); print(nm,ok,n,s)
    if ok: from lowd import polish; y=point(P,G,polish(P,G,[0,1],np.array(x)[[0,1]],[1e-6]*2,[1,1])); print(objective(P,y),violation(P,y)); print(rec(nm,thr,'rigorous','second-order interval branch and bound on 2 free inputs, %d boxes'%n,x=list(y)))
EOF
perl -e 'alarm 80; exec @ARGV' .venv/bin/python gibbs.py ex6_2_11 60 2>&1 | cut -c1-500
