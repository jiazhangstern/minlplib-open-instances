"""second-order moment constraints on small bus sets, added to the chordal SDP of pf2/relax3.
Y[p,q]=V_i V_j conj(V_k V_l), p=(i<=j), q=(k<=l). W_ab = V_a conj(V_b) = r - i q for a<b (convention of pf2)."""
import os, numpy as np, math, inspect, itertools, collections, pf2, relax3 as _r; from relax3 import *
ABL=os.environ.get('ABL','')        # parts switched off for tests
def _gen(src): return src
_s=inspect.getsource(pf2.relax2).replace('def relax2(','def relax4(').replace('fix={}):','fix={},OPT={},OS=1.):',1).replace("s.time_limit=tl","s.time_limit=tl; [setattr(s,a,b) for a,b in OPT.items()]").replace("osc=max(1.,np.abs(c).max()/10) if not feas else 1.","osc=(max(1.,np.abs(c).max()/10) if not feas else 1.)*OS")
a="if e: row({e[0]:-e[1]*(1. if p==q else s2)},0.)"; assert a in _s; _s=_s.replace(a,"if e: row({v_:-c_*(1. if p==q else s2) for v_,c_ in (e if isinstance(e,list) else [e])},0.)")
_c=inspect.getsource(pf2.check2).replace('def check2(','def check4('); a="for (p,q),(v,s) in M.items(): r[v]-=S[p,q]*s*(1 if p==q else 2)"; assert a in _c
_c=_c.replace(a,"for (p,q),e_ in M.items():\n            for v,s in (e_ if isinstance(e_,list) else [e_]): r[v]-=S[p,q]*s*(1 if p==q else 2)")
exec(_s); exec(_c)
def add(d,k,c):
    if c: d[k]=d.get(k,0.)+c
class Region:
    def __init__(R,K,lo,hi,S,Yall):
        R.K=K; R.S=S=sorted(S); R.lo,R.hi=lo,hi; R.pairs=[(a,b) for i,a in enumerate(S) for b in S[i:]]; R.Y=Yall; R.n0=K.n
        for i,a in enumerate(S):
            for b in S[i+1:]:
                if (a,b) not in K.W: m=math.sqrt(hi[K.bus[a]]*hi[K.bus[b]])*(1+1e-12); K.W[a,b]=(R.new(-m,m),R.new(-m,m))
    def new(R,l,h): R.K.lo.append(l);R.K.hi.append(h);R.lo.append(l);R.hi.append(h);R.K.n+=1;return R.K.n-1
    def w(R,a,b):
        """V_a conj(V_b) as (real dict, imag dict)"""
        K=R.K
        if a==b: return {K.bus[a]:1.},{}
        r,q=K.W[min(a,b),max(a,b)]; return {r:1.},{q:-1. if a<b else 1.}
    def y(R,i,j,k,l):
        """V_i V_j conj(V_k V_l)"""
        p,q=tuple(sorted((i,j))),tuple(sorted((k,l))); s=1.
        if p>q: p,q=q,p; s=-1.
        key=(p,q)
        if key not in R.Y:
            h=[R.hi[R.K.bus[b]] for b in p+q]; m=math.sqrt(math.prod(h))*(1+1e-12)
            if p==q: R.Y[key]=(R.new(R.lo[R.K.bus[p[0]]]*R.lo[R.K.bus[p[1]]]*(1-1e-12),m),None)
            else: R.Y[key]=(R.new(-m,m),R.new(-m,m))
        re,im=R.Y[key]; return {re:1.},({im:s} if im is not None else {})
    def herm(R,n,f):
        """complex Hermitian n x n given by f(i,j)->(re dict, im dict), as a real psd block"""
        M={}
        for i in range(n):
            for j in range(i,n):
                re,im=f(i,j); re=[(v,c) for v,c in re.items() if c]; im=[(v,c) for v,c in im.items() if c]
                if re: M[i,j]=re; M[i+n,j+n]=re
                if i!=j and im: M[i,j+n]=[(v,-c) for v,c in im]; M[j,i+n]=im
        for (a,b) in list(M):
            if a>b: M[b,a]=M.pop((a,b))
        R.K.psd.append((2*n,M))
    def moments(R,one,eqs=()):
        P=R.pairs; R.herm(len(P),lambda i,j:R.y(*P[i],*P[j]))
        # rotation-invariant quadratics: 1, |V_i|^2, Re, Im of V_i conj V_j
        B=[None]+[(a,a,'r') for a in R.S]+[(a,b,t) for i,a in enumerate(R.S) for b in R.S[i+1:] for t in 'ri']; M={}
        def part(x,t): return x[0] if t=='r' else x[1]
        for i,f in enumerate(B):
            for j in range(i,len(B)):
                g=B[j]; d={}
                if f is None and g is None: d={one:1.}
                elif f is None: d=dict(part(R.w(g[0],g[1]),g[2]))
                else:
                    a,b,s=f; c,e,t=g; AB=R.y(a,c,b,e); AC=R.y(a,e,b,c)          # A=Va Vb*, B=Vc Ve* ; AB and A conj(B)
                    if s=='r' and t=='r': q=[(AB[0],.5),(AC[0],.5)]
                    elif s=='i' and t=='i': q=[(AB[0],-.5),(AC[0],.5)]
                    elif s=='r' and t=='i': q=[(AB[1],.5),(AC[1],-.5)]           # Re A Im B = (Im(AB)-Im(A B*))/2
                    else: q=[(AB[1],.5),(AC[1],.5)]                              # Im A Re B
                    for x,c_ in q:
                        for v,z in x.items(): add(d,v,c_*z)
                d=[(v,c) for v,c in d.items() if c]
                if d: M[i,j]=d
        if not eqs: R.K.psd.append((len(B),M)); return
        # every equality h=0 makes the block singular (h is in its kernel): keep only the block on the complement
        pos={f:i for i,f in enumerate(B)}; H=np.zeros((len(eqs),len(B)))
        for r_,(g,c0) in enumerate(eqs):
            H[r_,0]=c0
            for a,b,cr,ci in g:
                H[r_,pos[a,b,'r']]+=cr
                if a!=b: H[r_,pos[a,b,'i']]+=ci
        piv=[]; H=H/np.abs(H).max(1,keepdims=True)
        for r_ in range(len(H)):
            q=np.unravel_index(np.abs(H[r_:]).argmax(),H[r_:].shape); H[[r_,r_+q[0]]]=H[[r_+q[0],r_]]; c=q[1]
            if abs(H[r_,c])<1e-9: break
            H[r_]/=H[r_,c]; piv.append(c)
            for k_ in range(len(H)):
                if k_!=r_: H[k_]-=H[k_,c]*H[r_]
        free=[j for j in range(len(B)) if j not in piv]; N=[{j:1.,**{p:-H[r_,j] for r_,p in enumerate(piv) if abs(H[r_,j])>1e-13}} for j in free]; M2={}
        for i in range(len(N)):
            for j in range(i,len(N)):
                d={}
                for p,x in N[i].items():
                    for q,y in N[j].items():
                        for v,c in M.get((min(p,q),max(p,q)),()): add(d,v,c*x*y)
                d=[(v,c) for v,c in d.items() if abs(c)>1e-13]
                if d: M2[i,j]=d
        R.K.psd.append((len(N),M2))
    def times(R,g,c0,k,l):
        """(g + c0)*V_k conj(V_l) ; g = list of (a,b,re coef,im coef): sum re*Re(VaVb*) + im*Im(VaVb*)"""
        re,im={},{}
        for a,b,cr,ci in g:
            A=R.y(a,k,b,l); B=R.y(b,k,a,l)          # Va Vb* Vk Vl*  and its a<->b partner
            for v,c in A[0].items(): add(re,v,c*cr/2); add(im,v,-c*ci/2)
            for v,c in A[1].items(): add(im,v,c*cr/2); add(re,v,c*ci/2)
            for v,c in B[0].items(): add(re,v,c*cr/2); add(im,v,c*ci/2)
            for v,c in B[1].items(): add(im,v,c*cr/2); add(re,v,-c*ci/2)
        if c0:
            r,i=R.w(k,l)
            for v,c in r.items(): add(re,v,c*c0)
            for v,c in i.items(): add(im,v,c*c0)
        return re,im
    def equality(R,g,c0):
        s=1/max(max(abs(c),abs(d)) for _,_,c,d in g)
        for i,k in enumerate(R.S):
            for l in R.S[i:]:
                for d in R.times(g,c0,k,l):
                    d={v:c*s for v,c in d.items() if abs(c)>1e-13/s}
                    if d: R.K.L.append((d,0.,0.))
    def inequality(R,g,c0):
        s=1/max(max(abs(c),abs(d)) for _,_,c,d in g); g=[(a,b,c*s,d*s) for a,b,c,d in g]; S=R.S; R.herm(len(S),lambda i,j:R.times(g,c0*s,S[i],S[j]))
    def square(R,g,h):
        """product of two quadratics as a linear form in Y"""
        d={}
        for a,b,cr,ci in g:
            for c,e,dr,di in h:
                AB=R.y(a,c,b,e); AC=R.y(a,e,b,c)
                for x,c_ in ((AB[0],.5*cr*dr-.5*ci*di),(AC[0],.5*cr*dr+.5*ci*di),(AB[1],.5*cr*di+.5*ci*dr),(AC[1],-.5*cr*di+.5*ci*dr)):
                    for v,z in x.items(): add(d,v,c_*z)
        return d
def forms(K):
    """every variable defined by a row  x = linear form in W ; returns {x:(g,c0)}"""
    inv={v:b for b,v in K.bus.items()}; own={}
    for (a,b),(r,q) in K.W.items(): own[r]=(a,b,0); own[q]=(a,b,1)
    def conv(l):
        g=collections.defaultdict(lambda:[0.,0.]); rest={}
        for v,c in l.items():
            if v in inv: g[inv[v],inv[v]][0]+=c
            elif v in own: a,b,t=own[v]; g[a,b][t]+=c if t==0 else -c         # q = -Im(Va Vb*)
            else: rest[v]=c
        return g,rest
    F={}
    for l,a,z in K.L:
        if a==z:
            g,rest=conv(l)
            if len(rest)==1 and g: (x,c),=rest.items(); F.setdefault(x,({k:(-u/c,-w/c) for k,(u,w) in g.items()},a/c))
    return F,conv
def strengthen(K,lo,hi,regions,log=True,small=2,only=None):
    """regions: list of bus sets. adds variables, psd blocks and rows to K; extends lo,hi in place"""
    F,conv=forms(K); rows=list(K.L); discs=list(K.disc); nr=len(rows); one=K.n; K.lo.append(1.);K.hi.append(1.);lo.append(1.);hi.append(1.);K.n+=1; Y={}; info=collections.Counter()
    indisc={v for vs,_ in discs for v in vs}; at=collections.defaultdict(list); cons=[]         # cons: (form, L, U) meaning L<=form<=U ; at[bus] = indices
    def reg(G,L_,U_):
        G=[(a_,b_,u,v) for (a_,b_),(u,v) in G.items() if abs(u)+abs(v)>1e-12]
        L_=L_ if L_>-1e4 else -INF; U_=U_ if U_<1e4 else INF                          # huge ranges carry no information
        if not G or not (math.isfinite(L_) or math.isfinite(U_)): return
        s=1/max(max(abs(u),abs(v)) for _,_,u,v in G); cons.append(([(a_,b_,u*s,v*s) for a_,b_,u,v in G],L_*s,U_*s,{x for a_,b_,_,_ in G for x in (a_,b_)})); at[G[0][0]].append(len(cons)-1)
    for l,a,z in rows:
        g,rest=conv(l)
        if not rest and all(k_[0]==k_[1] for k_ in g): continue
        G=collections.defaultdict(lambda:[0.,0.]); c0=0.; f0=f1=0.
        for k_,(u,v) in g.items(): G[k_][0]+=u;G[k_][1]+=v
        for x,c in rest.items():
            if x in F:
                f,c1=F[x]; c0+=c*c1
                for k_,(u,v) in f.items(): G[k_][0]+=c*u;G[k_][1]+=c*v
            else: f0+=min(c*lo[x],c*hi[x]); f1+=max(c*lo[x],c*hi[x])
        reg(G,a-c0-f1,z-c0-f0)
    for x,(f,c1) in F.items():
        if x not in indisc and (only is None or x in only): reg({k_:[u,v] for k_,(u,v) in f.items()},lo[x]-c1,hi[x]-c1)
    dl=collections.defaultdict(list)
    for vs,Sm in discs:
        if all(v in F and F[v][1]==0 for v in vs): g=[[(a_,b_,u,w) for (a_,b_),(u,w) in F[v][0].items()] for v in vs]; dl[g[0][0][0]].append((g,Sm,{x for q in g for a_,b_,_,_ in q for x in (a_,b_)}))
    for S in regions:
        k0=len(K.L); R=Region(K,lo,hi,S,Y); SS=set(R.S); R.moments(one,[(cons[k][0],-(cons[k][1]+cons[k][2])/2) for b in R.S for k in at[b] if cons[k][3]<=SS and cons[k][2]-cons[k][1]<1e-9]); I=[]; ne=0
        for b in R.S: w=K.bus[b]; I.append(([(b,b,-1.,0.)],hi[w])); I.append(([(b,b,1.,0.)],-lo[w]))
        nv=len(I)
        for b in R.S:
            for k in at[b]:
                g,L_,U_,B=cons[k]
                if not B<=SS: continue
                if U_-L_<1e-9:
                    if 'E' not in ABL: R.equality(g,-(L_+U_)/2); ne+=1
                    continue
                if math.isfinite(U_): I.append(([(p,q,-u,-v) for p,q,u,v in g],U_))
                if math.isfinite(L_): I.append((g,-L_))
        # products of two equalities appear twice: keep an independent set of rows
        E_=K.L[k0:]; vs_=sorted({v for l,_,_ in E_ for v in l}); ix_={v:i for i,v in enumerate(vs_)}
        if E_:
            import scipy.linalg as sl_; A_=np.zeros((len(vs_),len(E_)))
            for j_,(l,_,_) in enumerate(E_):
                for v,c in l.items(): A_[ix_[v],j_]=c
            A_/=np.linalg.norm(A_,axis=0); r_,p_=sl_.qr(A_,mode='r',pivoting=True); d_=np.abs(np.diag(r_)); rk=int((d_>1e-9*d_[0]).sum()); keep_=sorted(p_[:rk]); del K.L[k0:]; K.L+=[E_[i] for i in keep_]; info['dependent rows dropped']+=len(E_)-rk
        for q_,(g,c0) in enumerate(I):
            if ('V' in ABL and q_<nv) or ('R' in ABL and q_>=nv): continue
            R.inequality(g,c0)
        pr=[(i,j) for i in range(len(I)) for j in range(i+1,len(I)) if len(R.S)<=small or (i>=nv and j==i+1 and [q[:2] for q in I[i][0]]==[q[:2] for q in I[j][0]])]
        if 'P' in ABL: pr=[]
        for i,j in pr:                                                        # (g+a)(h+b) >= 0
            (g,a),(h,b)=I[i],I[j]; d=R.square(g,h)
            for f,c in ((g,b),(h,a)):
                for p,q,u,v in f:
                    re,im=R.w(p,q)
                    for x,t in re.items(): add(d,x,c*u*t)
                    for x,t in im.items(): add(d,x,c*v*t)
            d={x:t for x,t in d.items() if abs(t)>1e-13}
            if d: s=1/max(map(abs,d.values())); K.L.append(({x:t*s for x,t in d.items()},-a*b*s,INF))
        nd=0
        for b in R.S:
            for g,Sm,B in dl[b]:
                if B<=SS and 'D' not in ABL:
                    d={}
                    for q in g:
                        for x,c in R.square(q,q).items(): add(d,x,c)
                    s=1/max(map(abs,d.values())); K.L.append(({v:c*s for v,c in d.items()},-INF,Sm*Sm*s*(1+1e-12))); nd+=1
        info['regions of %d'%len(R.S)]+=1; info['equalities']+=ne; info['inequalities']+=len(I)-nv; info['products']+=len(pr); info['line limits']+=nd
    if log: print('second-order',dict(info),'extra variables',K.n-one,'moments',len(Y),'rows',len(K.L)-nr,flush=True)
    return Y,one
def lift_point(K,V,Y,one,x0):
    """values of all variables at complex voltages V (dict bus->V)"""
    x=np.full(K.n,np.nan); x[:len(x0)]=x0; x[one]=1.
    for b,w in K.bus.items(): x[w]=abs(V[b])**2
    for (a,b),(r,q) in K.W.items(): z=V[a]*np.conj(V[b]); x[r]=z.real; x[q]=-z.imag
    for ((i,j),(k,l)),(re,im) in Y.items():
        z=V[i]*V[j]*np.conj(V[k]*V[l]); x[re]=z.real
        if im is not None: x[im]=z.imag
    return x

def pick(K,xs,G,th,ms):
    """bus sets {b}+neighbours for the end points of lines whose 2x2 block is not rank one"""
    R=set()
    for (a,b) in K.edges:
        r,q=K.W[a,b]; e=1-(xs[r]**2+xs[q]**2)/(xs[K.bus[a]]*xs[K.bus[b]])
        if e>th:
            R.add(frozenset((a,b)))
            for c in (a,b):
                if G.degree(c)+1<=ms: R.add(frozenset([c,*G[c]]))
    out=[]
    for s in sorted(R,key=len,reverse=True):
        if not any(s<t for t in out): out.append(s)
    return [sorted(s) for s in out]
