"""infeas1: guaranteed curvature bound.  Every quantity g is carried as (v, grad, rho): |g(c+s d) - v - s grad.d| <= s^2 rho for all d in the box, 0<=s<=1."""
import re,sys,numpy as np; from inf2 import *
nz=40
class Bx_:
    lo=None;hi=None;dirs=None
def Ls(g):
    a=np.where(g>0,g*Bx_.hi,g*Bx_.lo).sum(-1); b=np.where(g>0,g*Bx_.lo,g*Bx_.hi).sum(-1); return np.maximum(a,-b)
class Jt:
    __slots__=('v','g','r')
    def __init__(s,v,g,r): s.v=np.asarray(v,float); s.g=np.asarray(g,float); s.r=np.asarray(r,float)
    def __add__(a,b): return Jt(a.v+b.v,a.g+b.g,a.r+b.r) if isinstance(b,Jt) else Jt(a.v+b,a.g+0*np.asarray(b)[...,None],a.r)
    __radd__=__add__
    def __neg__(a): return Jt(-a.v,-a.g,a.r)
    def __sub__(a,b): return a+(-b)
    def __mul__(a,b):
        if not isinstance(b,Jt): b=np.asarray(b,float); return Jt(a.v*b,a.g*b[...,None],a.r*np.abs(b))
        la,lb_=Ls(a.g),Ls(b.g); return Jt(a.v*b.v,a.v[...,None]*b.g+b.v[...,None]*a.g,np.abs(a.v)*b.r+np.abs(b.v)*a.r+la*lb_+la*b.r+lb_*a.r+a.r*b.r)
    __rmul__=__mul__
    def ix(a,*k): return Jt(a.v[k],a.g[k],a.r[k])
def fn(a,f,df,d2sup):
    L_=Ls(a.g)+a.r; return Jt(f(a.v),df(a.v)[...,None]*a.g,np.abs(df(a.v))*a.r+.5*d2sup(a.v-L_,a.v+L_)*L_**2)
jexp=lambda a:fn(a,np.exp,np.exp,lambda lo,hi:np.exp(hi))
def jpow(a,p_):
    f=lambda x:x**p_; assert (a.v-Ls(a.g)-a.r>0).all(),'range reaches zero'; return fn(a,f,lambda x:p_*x**(p_-1),lambda lo,hi:abs(p_*(p_-1))*np.maximum(lo**(p_-2),hi**(p_-2)))
# --- model data from the parsed rows: ln w_i = a_i - b_i p_i + gam_i*I_cat
def lincoef(t,mult=1.,o=None):
    o={} if o is None else o
    if t[0]=='n': o[None]=o.get(None,0)+mult*float(t[1])
    elif t[0]=='v': o[t[1]]=o.get(t[1],0)+mult
    elif t[0]=='+': [lincoef(q,mult,o) for q in t[1:]]
    elif t[0]=='-': lincoef(t[1],mult,o); lincoef(t[2],-mult,o)
    elif t[0]=='neg': lincoef(t[1],-mult,o)
    elif t[0]=='*':
        c=[q for q in t[1:] if q[0]=='n' or (q[0]=='neg' and q[1][0]=='n')]; r=[q for q in t[1:] if q not in c]; assert len(r)==1,t; m=mult
        for q in c: m*=float(q[1]) if q[0]=='n' else -float(q[1][1])
        lincoef(r[0],m,o)
    else: raise ValueError(t[0])
    return o
IDX={}
for k in range(P.m):
    c_={j:float(c) for j,c in P.J[k].items() if c}
    if P.cl[k]==P.cu[k]==0 and not NLV[k]:
        for h_ in (208,209):
            if h_ in c_ and all(j<64 or j==h_ for j in c_): IDX[h_]=np.array([-c_.get(j,0)/c_[h_] for j in range(64)])
print('index definitions found',{k:round(v.sum(),4) for k,v in IDX.items()})
La=np.zeros(64); LG=np.zeros((64,64))     # ln w = La + LG p
for k in range(40,104):
    i=next(j for j,c in P.J[k].items() if c)-104; e=P.con[k]; assert e[0]=='neg' and e[1][0]=='exp' and float(P.J[k][104+i])==1 and P.cl[k]==0; o=lincoef(e[1][1]); La[i]=o.pop(None,0.)
    for j,c in o.items(): LG[i]+=c*IDX[j] if j in IDX else c*np.eye(64)[j]
# stores: denominator x64+s, average price x212+s with log row, volume x168+s
ST=[]; ob=P.obj
def flat(t): return [q for b in t[1:] for q in flat(b)] if t[0]=='+' else [t]
cost={}
for t in flat(ob):
    # ((sum x_{104+i}*(p_i - c_i)) * volume)/denominator
    assert t[0]=='/' and t[1][0]=='*' and t[2][0]=='v',(t[0],); den=t[2][1]; body,volv=t[1][1],t[1][2][1]; it={}
    for q in flat(body):
        a,b=q[1],q[2]; assert a[0]=='v' and b[0]=='+'; i=a[1]-104; cs=lincoef(b); assert cs[i]==1 and len(cs)==2; it[i]=-cs[None]
    kd=next(k for k in range(P.m) if P.J[k].get(den) and all(j==den or 104<=j<168 for j,c in P.J[k].items() if c) and P.cl[k]==P.cu[k]); its={j-104 for j,c in P.J[kd].items() if c and j!=den}; assert its==set(it) and all(float(P.J[kd][j+104])==-float(P.J[kd][den]) for j in its)
    kl=next(k for k in range(104,144) if NLV[k]=={volv}); o=lincoef(P.con[kl][1]); av,be=next((j,float(c)) for j,c in P.J[kl].items() if c); assert o[volv]==1; ka=next(k for k in range(40) if P.J[k].get(av) and P.con[k]); pc=P.con[ka]; assert pc[0]=='/' and pc[2]==('v',den) or pc[0]!='/' ,pc[0]
    ST.append((np.array(sorted(it)),np.array([it[i] for i in sorted(it)]),P.cl[kl],be,o[None],ka,den))
print('stores',len(ST),'items per store',[len(s_[0]) for s_ in ST])
LGz=LG@Nb   # d ln w / dz
def value(z):
    pr=Nb@z; tot=0
    for I,c,A,be,k0,_,_ in ST: w=np.exp(La[I]+LG[I]@pr); th=w/w.sum(); q=th@pr[I]; tot+=(np.exp(A-be*q)-k0)*(th@(pr[I]-c))
    return tot
def hess(z,want=False):
    """jet of the 40x40 Hessian of f at centre z over the box Bx_"""
    pr=Nb@z; H_=Jt(np.zeros((nz,nz)),np.zeros((nz,nz,nz)),np.zeros((nz,nz)))
    for I,c,A,be,k0,_,_ in ST:
        w=np.exp(La[I]+LG[I]@pr); th0=w/w.sum(); n=len(I); D0=LGz[I]; dl=D0-th0@D0                       # shifted log-demand slopes: mean zero at the centre
        # ln(theta_i)= const + dl_i.d s + remainder: ln W remainder <= 1/2 sup Var <= 1/8 range^2
        rng_=np.array([np.where(dl>0,dl*Bx_.hi,dl*Bx_.lo).sum(1).max(),-np.where(dl>0,dl*Bx_.lo,dl*Bx_.hi).sum(1).min()]).sum()
        half=np.abs(dl)*0; pairvar=rng_**2/8
        th=jexp(Jt(np.log(th0),dl,np.full(n,pairvar))); q0=th0@pr[I]; Pj=Jt(pr[I]-q0,Nb[I],np.zeros(n)); m0=th0@(pr[I]-c); Mj=Jt(pr[I]-c-m0,Nb[I],np.zeros(n))
        def E(X,co): # sum_i theta_i X_i co_i...  (X jet or None)
            y=th if X is None else X; k=co.ndim-1; return Jt(np.tensordot(y.v,co,(0,0)),np.moveaxis(np.tensordot(y.g,co,(0,0)),0,-1),np.tensordot(y.r,np.abs(co),(0,0)))
        one=np.ones(n); N_=Nb[I]; dd=dl[:,:,None]*dl[:,None,:]; nd=N_[:,:,None]*dl[:,None,:]; nd=nd+nd.transpose(0,2,1); tP=th*Pj; tM=th*Mj
        ed=E(None,dl); en=E(None,N_); edd=E(None,dd); end=E(None,nd)
        ex=lambda a,ax: Jt(np.expand_dims(a.v,ax),np.expand_dims(a.g,ax),np.expand_dims(a.r,ax)); br=lambda a: Jt(np.broadcast_to(a.v,(nz,nz)),np.broadcast_to(a.g,(nz,nz,nz)),np.broadcast_to(a.r,(nz,nz)))
        def sec(tX):
            e1=E(tX,one); e1d=E(tX,dl); e1dd=E(tX,dd); first=en+e1d-br1(e1)*ed; S=end-sym(en,ed)+e1dd-sym(e1d,ed)-brr(e1)*edd+(brr(e1)*2.)*(br(ex(ed,1))*br(ex(ed,0))); return e1,first,S
        br1=lambda a: Jt(np.broadcast_to(a.v,(nz,)),np.broadcast_to(a.g,(nz,nz)),np.broadcast_to(a.r,(nz,))); brr=lambda a: Jt(np.broadcast_to(a.v,(nz,nz)),np.broadcast_to(a.g,(nz,nz,nz)),np.broadcast_to(a.r,(nz,nz))); sym=lambda a,b: br(ex(a,1))*br(ex(b,0))+br(ex(a,0))*br(ex(b,1))
        eq,q1,q2=sec(tP); em,m1,m2=sec(tM); q=eq+q0; m=em+m0; X_=jexp(q*(-be)+A); V=X_+(-k0); V1=X_*(-be); V2=X_*(be*be)
        H_=H_+brr(V2*m)*(br(ex(q1,1))*br(ex(q1,0)))+brr(V1*m)*q2+brr(V1)*sym(q1,m1)+brr(V)*m2
    return H_
def certify(z,lo,hi,verbose=False):
    """smallest value of the segment test; >=0 means f(x) <= f(z)+grad f(z).(x-z) on the box"""
    Bx_.lo=np.minimum(lo-z,0); Bx_.hi=np.maximum(hi-z,0); h=-hess(z); i=np.arange(nz); dg=h.ix(i,i); s_=jpow(dg,-.5); br=lambda a,ax: Jt(np.broadcast_to(np.expand_dims(a.v,ax),(nz,nz)),np.broadcast_to(np.expand_dims(a.g,ax),(nz,nz,nz)),np.broadcast_to(np.expand_dims(a.r,ax),(nz,nz))); G=h*br(s_,1)*br(s_,0); G.g[i,i]=0; G.r[i,i]=0
    lam=np.linalg.eigvalsh((G.v+G.v.T)/2)[0]; r1=np.linalg.norm(np.maximum(Ls(G.g),Ls(G.g).T),2); r2=np.linalg.norm(np.maximum(G.r,G.r.T),2); k1=(Ls(dg.g)/dg.v).max(); k2=(dg.r/dg.v).max(); S=np.linspace(0,1,2001); t=lam-S*r1-S**2*r2; wt=np.where(t>0,np.maximum(1-S*k1-S**2*k2,0),1+S*k1+S**2*k2); val_=np.trapezoid(2*(1-S)*t*wt,S)
    if verbose: print('eigenvalue %.3f first-order %.3f remainder %.3f diagonal change %.3f+%.3f -> test %.3f'%(lam,r1,r2,k1,k2,val_))
    return val_
if __name__=='__main__':
    l,u=L[reps],U[reps]; Xs=np.clip(X[reps],l,u); print('value',value(Xs)); Bx_.lo=l-Xs; Bx_.hi=u-Xs; h=hess(Xs); T_=Nb.T@np.array(F(X[:64])[2])@Nb; print('Hessian error at centre %.1e'%(np.abs(h.v-T_).max()/np.abs(T_).max())); rng=np.random.default_rng(0); bad=0
    for q_ in range(200):
        x=l+(u-l)*rng.random(nz) if q_%2 else np.where(rng.random(nz)<.5,l,u); s1=rng.choice([.2,.5,1.]); y=Xs+s1*(x-Xs); hh=Nb.T@np.array(F(Nb@y)[2])@Nb; bad+=int((np.abs(hh-h.v-h.g@(y-Xs))>s1*s1*h.r+1e-6).sum())
    print('enclosure violations over 200 points',bad); certify(Xs,l,u,True)
    for sh in (.75,.5,.25): certify(Xs,Xs+(l-Xs)*sh,Xs+(u-Xs)*sh,True)
