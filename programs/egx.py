"""eg_*: min t s.t. t*b_k + g_k(x) in [l,u], g_k = c0 + sum_j c_j prod_i exp(-a (s*x_i-p)^2).  extract(): exact structure, checked against the evaluator."""
from nl import *; import numpy as np
def num(e):
    if e[0]=='n': return float(e[1])
    if e[0]=='neg': a=num(e[1]); return None if a is None else -a
    return None
def aff(e):                                           # -> (const,{var:coef})
    o=e[0]
    if o=='n': return float(e[1]),{}
    if o=='v': return 0.,{e[1]:1.}
    if o=='neg': c,d=aff(e[1]); return -c,{k:-v for k,v in d.items()}
    if o=='+':
        c=0.;d={}
        for a in e[1:]:
            q,r=aff(a); c+=q
            for k,v in r.items(): d[k]=d.get(k,0)+v
        return c,d
    if o=='-': c,d=aff(e[1]); q,r=aff(e[2]); d=dict(d); [d.__setitem__(k,d.get(k,0)-v) for k,v in r.items()]; return c-q,d
    if o=='*':
        for a,b in ((e[1],e[2]),(e[2],e[1])):
            m=num(a)
            if m is not None: c,d=aff(b); return m*c,{k:m*v for k,v in d.items()}
    raise ValueError(o)
def terms(e,s=1.,P=None):
    o=e[0]
    if o=='v' and e[1]>=P.n: return terms(P.ce[e[1]-P.n],s,P)
    if o=='v': return [(s,('lin',e[1]))]
    if o=='*':                                        # constant times a sum / variable
        for a,b in ((e[1],e[2]),(e[2],e[1])):
            m=num(a)
            if m is not None: return terms(b,s*m,P)
    if o=='neg': return terms(e[1],-s,P)
    if o=='+': return [t for a in e[1:] for t in terms(a,s,P)]
    if o=='-': return terms(e[1],s,P)+terms(e[2],-s,P)
    c=[s];f=[]
    def fac(e):
        if e[0]=='*': fac(e[1]);fac(e[2]);return
        if e[0]=='neg': c[0]=-c[0]; fac(e[1]);return
        m=num(e)
        if m is not None: c[0]*=m;return
        assert e[0]=='exp',e[0]
        g=[1.];sq=[]
        def h(e):
            if e[0]=='*': h(e[1]);h(e[2]);return
            if e[0]=='neg': g[0]=-g[0];h(e[1]);return
            m=num(e)
            if m is not None: g[0]*=m;return
            assert e[0]=='^' and num(e[2])==2; sq.append(aff(e[1]))
        h(e[1]); assert len(sq)==1 and len(sq[0][1])==1; (v,w),=sq[0][1].items(); f.append((v,g[0]*w*w,-sq[0][0]/w))   # exp(A (x-p)^2)
    fac(e); return [(c[0],f)]
def extract(nm):
    P=read(nm); assert P.obj is None or num(P.obj)==0 or P.obj==('n',0) or True; t,=[j for j,c in P.g.items() if c]; assert P.g[t]==1 and P.sense=='min'; X=[j for j in range(P.n) if j!=t]; ix={v:i for i,v in enumerate(X)}; K=[]
    for k in range(P.m):
        T=terms(P.con[k],1.,P) if P.con[k] else []; b=P.J[k].get(t,0.)+sum(c for c,f in T if f and f[0]=='lin' and f[1]==t); L0=[(f[1],c) for c,f in T if f and f[0]=='lin']; T=[q for q in T if not(q[1] and q[1][0]=='lin')]; lin=np.zeros(len(X))
        for j,c in [*P.J[k].items(),*L0]:
            if j!=t: lin[ix[j]]+=c
        c0=sum(c for c,f in T if not f); T=[(c,f) for c,f in T if f]; C=np.array([c for c,_ in T]); A=np.zeros((len(T),len(X)));Q=np.zeros((len(T),len(X)))
        for i,(_,f) in enumerate(T):
            assert len({v for v,_,_ in f})==len(f)
            for v,a,p in f: assert a<=0; A[i,ix[v]]=-a; Q[i,ix[v]]=p
        K.append((b,c0,C,A,Q,P.cl[k],P.cu[k],lin))
    rng=np.random.default_rng(1)
    for _ in range(20):
        x=np.array([rng.uniform(P.lb[j],P.ub[j]) if j!=t else rng.normal() for j in range(P.n)]); y=x[X]
        for k,(b,c0,C,A,Q,l,u,lin) in enumerate(K): v=c0+lin@y+C@np.exp(-(A*(y-Q)**2).sum(1))+b*x[t]; w=activity(P,k,x); assert abs(v-w)<1e-9*(1+abs(v)),(k,v,w)
    return P,X,t,K,[j in set(P.int) for j in X]
if __name__=='__main__':
    for nm in sys.argv[1:]:
        P,X,t,K,I=extract(nm); print(nm,'x bounds',[(P.lb[j],P.ub[j],'int' if i else '') for j,i in zip(X,I)],'t',P.lb[t],P.ub[t]); print('  lin',[int((k[7]!=0).sum()) for k in K]); print('  terms',[len(k[2]) for k in K],'b',[k[0] for k in K],'\n  l',[round(k[5],3) for k in K][-4:],'u',[k[6] for k in K][-4:])
