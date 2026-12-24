"""power-flow / transmission-switching: SOC and chordal-SDP relaxations with a bound check valid for ANY multipliers.
usage: pf2.py [soc|sdp] name..."""
from pf import *
import networkx as nx
def texp(e,P):
    """expand to {tuple(sorted atoms)}: coef ; atoms = var index or ('s'|'c',i,j) (i<j), sin sign pulled out"""
    o=e[0]
    if o=='n': return {():float(e[1])}
    if o=='v': return {(e[1],):1.} if e[1]<P.n else texp(P.ce[e[1]-P.n],P)
    if o=='+' or o=='-':
        r={}
        for k,a in enumerate(e[1:]):
            for t,c in texp(a,P).items(): r[t]=r.get(t,0)+(c if o=='+' or k==0 else -c)
        return r
    if o=='neg': return {t:-c for t,c in texp(e[1],P).items()}
    if o=='*':
        A,B=texp(e[1],P),texp(e[2],P); r={}
        for t,c in A.items():
            for u,d in B.items(): k=tuple(sorted(t+u,key=str)); r[k]=r.get(k,0)+c*d
        return r
    if o=='^':
        assert float(e[2][1])==2; return texp(('*',e[1],e[1]),P)
    if o in('sin','cos'):
        a={t:c for t,c in texp(e[1],P).items() if c}; assert len(a)==2 and all(len(t)==1 for t in a) and sorted(a.values())==[-1,1]
        i=[t[0] for t,c in a.items() if c==1][0]; j=[t[0] for t,c in a.items() if c==-1][0]
        if o=='cos': return {(('c',min(i,j),max(i,j)),):1.}
        return {(('s',min(i,j),max(i,j)),):1. if i<j else -1.}
    raise ValueError(o)
def canon2(P,offcopy=True):
    """atoms -> lifted variables. returns K with rows L, discs, cones, bus, pairs W, switch data"""
    Z=set(P.int); T=[texp(P.con[k],P) if P.con[k] else {} for k in range(P.m)]
    for k in range(P.m):
        for j,c in P.J[k].items():
            if c: T[k][(j,)]=T[k].get((j,),0)+c
    T=[{t:c for t,c in p.items() if c} for p in T]
    polar=any(isinstance(a,tuple) for p in T for t in p for a in t)
    K=C(); K.n=P.n; K.lo=list(map(float,P.lb)); K.hi=list(map(float,P.ub)); K.L=[]; K.disc=[]; K.cones=[]; K.z=Z; K.name=P.name; K.eps=0.
    def new(l,h): K.lo.append(l);K.hi.append(h);K.n+=1;return K.n-1
    busv={}; skip=set()
    if polar:
        th={}                                  # theta index -> v index
        for p in T:
            for t in p:
                tr=[a for a in t if isinstance(a,tuple)]
                if tr:
                    (_,i,j),=tr; vs=[a for a in t if not isinstance(a,tuple) and a not in Z]; assert len(vs)==2
                    for q in (i,j): th[q]=th[q]&set(vs) if q in th else set(vs)
        for _ in range(50):
            one={next(iter(s)) for s in th.values() if len(s)==1}; ch=False
            for q in th:
                if len(th[q])>1 and th[q]&one: th[q]-=one; ch=True
            if not ch: break
        # buses with a single neighbour may be ambiguous: resolve through the product structure (v_i,v_j,theta_i,theta_j) + v^2 row owner is irrelevant to the bound
        amb=[q for q in th if len(th[q])!=1]
        if amb: raise ValueError(('ambiguous',[(P.vn[q],[P.vn[a] for a in th[q]]) for q in amb]))
        th={q:next(iter(s)) for q,s in th.items()}; assert len(set(th.values()))==len(th)
        vb={v:(-INF,INF) for v in th.values()}; K.volt=set(th)|set(vb); K.th=dict(th)
        for k,p in enumerate(T):
            if len(p)==1:
                (t,c),=p.items()
                if len(t)==1 and t[0] in vb: a,b=sorted((P.cl[k]/c,P.cu[k]/c)); l,h=vb[t[0]]; vb[t[0]]=(max(l,a),min(h,b)); skip.add(k)
                elif len(t)==1 and t[0] in th: skip.add(k)
        for v,(l,h) in vb.items():
            l=max(l,P.lb[v]); h=min(h,P.ub[v]); assert l>=0 and h<INF; busv[v]=new(l*l,h*h)
        key=lambda t:None
        def lift(t):
            z=[a for a in t if a in Z]; r=[a for a in t if a not in Z]; tr=[a for a in r if isinstance(a,tuple)]; vs=[a for a in r if not isinstance(a,tuple)]
            z=z[0] if z else None
            if tr:
                k_,i,j=tr[0]; a,b=th[i],th[j]; assert sorted((a,b))==sorted(vs)
                s,u=min(a,b),max(a,b)
                if k_=='c': return z,('r',s,u),1.
                return z,('q',s,u),(-1. if s==a else 1.)       # wq = v_s v_u sin(th_u-th_s); sin(th_i-th_j)
            if len(vs)==2 and vs[0] in vb: assert vs[0]==vs[1]; return z,('w',vs[0]),1.
            return None
    else:
        K0=canon(P); pr={}                         # reuse verified bus detection
        for s in K0.bus:
            for v in s: pr[v]=s
        K.volt=K0.volt; bi={s:k for k,s in enumerate(sorted(K0.bus))}
        for s,w in K0.bus.items(): busv[bi[s]]=new(K0.lo[w],K0.hi[w])
        for k,p in enumerate(T):
            vt=[t for t in p if t and all(a in K.volt for a in t)]
            if vt and len(vt)==len(p) and not Z&{a for t in vt for a in t}:
                if len(p)==1 and len(vt[0])==1: skip.add(k)
                elif all(len(t)==2 and t[0]==t[1] for t in vt) and len({pr[t[0]] for t in vt})==1: skip.add(k)
        def lift(t):
            z=[a for a in t if a in Z]; vs=[a for a in t if a not in Z]; z=z[0] if z else None
            if len(vs)==2 and vs[0] in pr:
                (s,x),(u,y)=(pr[vs[0]],pr[vs[0]].index(vs[0])),(pr[vs[1]],pr[vs[1]].index(vs[1]))
                if s==u: assert x==y; return z,('d',bi[s],x),1.
                a,b=bi[s],bi[u]
                if a>b: a,b,x,y=b,a,y,x
                if x==y: return z,('rr',a,b,x),1.
                return z,('qq',a,b,x),(1. if x==0 else -1.)
            return None
    K.bus=busv; K.W={}; K.sw={}
    def cross(a,b):
        if (a,b) not in K.W:
            m=math.sqrt(K.hi[busv[a]]*K.hi[busv[b]])*(1+1e-15); K.W[a,b]=(new(-m,m),new(-m,m))
        return K.W[a,b]
    def merge(z,A):
        """collapse rectangular half-terms (e e + f f), returns {key:coef}"""
        R={}
        for (kk,c) in A.items():
            if kk[0] in('r','q','w'): R[kk]=R.get(kk,0)+c
        for nm,tg,ln in (('rr','r',3),('qq','q',3),('d','w',2)):
            G={}
            for kk,c in A.items():
                if kk[0]==nm: G.setdefault(kk[1:ln],{})[kk[ln]]=c
            for g,h in G.items():
                assert set(h)=={0,1} and abs(h[0]-h[1])<=1e-9*abs(h[0]),(P.name,g,h); K.eps=max(K.eps,abs(h[0]-h[1])); R[(tg,)+g]=R.get((tg,)+g,0)+h[0]
        return R
    def swv(z,a,b):
        if z not in K.sw:
            wa,wb=busv[a],busv[b]; r,q=cross(a,b); m=K.hi[r]
            on=[new(0,K.hi[wa]),new(0,K.hi[wb]),new(-m,m),new(-m,m)]; off=[new(0,K.hi[wa]),new(0,K.hi[wb]),new(-m,m),new(-m,m)]; K.sw[z]=((a,b),on,off)
            for x,y,w in zip(on,off,(wa,wb,r,q)): K.L.append(({w:1.,x:-1.,y:-1.},0.,0.))
            for x,y,w in ((on[0],off[0],wa),(on[1],off[1],wb)):
                l,h=K.lo[w],K.hi[w]; K.L+= [({x:1.,z:-h},-INF,0.),({x:1.,z:-l},0.,INF),({y:1.,z:h},-INF,h),({y:1.,z:l},l,INF)]
            K.cones.append(([on[2],on[3]],on[0],on[1])); K.cones.append(([off[2],off[3]],off[0],off[1]))
        assert K.sw[z][0]==(a,b); return K.sw[z][1]
    if polar:
        ang={}
        for k,p in enumerate(T):
            if k in skip or not all(len(t)==1 and t[0] in th for t in p): continue
            assert len(p)==2 and sorted(p.values())==[-1,1]; i=[t[0] for t,c in p.items() if c==1][0]; j=[t[0] for t,c in p.items() if c==-1][0]
            a,b=th[i],th[j]; l,h=P.cl[k],P.cu[k]                      # l<=th_a-th_b<=h
            if a>b: a,b,l,h=b,a,-h,-l
            o=ang.get((a,b),(-INF,INF)); ang[a,b]=(max(o[0],l),min(o[1],h)); skip.add(k)
        for (a,b),(l,h) in ang.items():                               # wq/wr=tan(th_b-th_a) in [-h,-l]; needs both sides inside (-pi/2,pi/2)
            if l>-1.5 and h<1.5:
                r,q=cross(a,b); K.lo[r]=max(K.lo[r],0.); K.L.append(({q:1.,r:-math.tan(-l)*(1+1e-12)},-INF,0.)); K.L.append(({q:1.,r:-math.tan(-h)*(1+1e-12)},0.,INF))
                if (-l)<0 or (-h)>0: raise ValueError('one-sided angle')
    for k,p in enumerate(T):
        if k in skip: continue
        A={}; l={}; sq={}
        for t,c in p.items():
            if len(t)==1: assert t[0] not in K.volt; l[t[0]]=l.get(t[0],0)+c; continue
            L_=lift(t)
            if L_: z,kk,s=L_; A.setdefault(z,{}); A[z][kk]=A[z].get(kk,0)+c*s
            else: assert len(t)==2 and t[0]==t[1]; sq[t[0]]=c
        if sq:
            assert not A and not l and len(set(sq.values()))==1 and P.cl[k]==-INF; K.disc.append((list(sq),math.sqrt(P.cu[k]/next(iter(sq.values()))))); continue
        for z,D in A.items():
            D=merge(z,D); bs=sorted({b for kk in D for b in kk[1:]})
            on=swv(z,*bs) if z is not None else None
            for kk,c in D.items():
                if kk[0]=='w': v=busv[kk[1]] if z is None else on[bs.index(kk[1])]
                else: v=(cross(*kk[1:]) if z is None else on[2:])['rq'.index(kk[0])]
                l[v]=l.get(v,0)+c
        l={v:c for v,c in l.items() if c}
        if len(l)==1:
            (v,c),=l.items(); a,b=P.cl[k]/c,P.cu[k]/c; a,b=(a,b) if c>0 else (b,a); K.lo[v]=max(K.lo[v],a);K.hi[v]=min(K.hi[v],b); continue
        K.L.append((l,P.cl[k],P.cu[k]))
    K.obj=full_poly(P); assert P.sense=='min'; K.psd=[]; K.edges=list(K.W)
    return K
def soc(K):
    for (a,b),(r,q) in K.W.items(): K.cones.append(([r,q],K.bus[a],K.bus[b]))
def sdp(K,maxc=60):
    G=nx.Graph(); G.add_nodes_from(K.bus); G.add_edges_from(K.edges); order=[]; H=G.copy(); cl=[]
    while H:                                             # minimum fill / degree elimination
        v=min(H,key=lambda u:(H.degree(u),u)); N=list(H[v]); cl.append(frozenset(N+[v]))
        for i,a in enumerate(N):
            for b in N[i+1:]: H.add_edge(a,b)
        H.remove_node(v)
    mx=[]
    for c in sorted(cl,key=len,reverse=True):
        if not any(c<=d for d in mx): mx.append(c)
    for c in mx:
        c=sorted(c)
        for i,a in enumerate(c):
            for b in c[i+1:]:
                if (a,b) not in K.W:
                    m=math.sqrt(K.hi[K.bus[a]]*K.hi[K.bus[b]]); K.W[a,b]=(K.n,K.n+1); K.lo+=[-m,-m];K.hi+=[m,m];K.n+=2
        if len(c)==2: r,q=K.W[tuple(c)]; K.cones.append(([r,q],K.bus[c[0]],K.bus[c[1]]))
        elif len(c)>2:
            k=len(c); M={}
            for i in range(k):
                w=K.bus[c[i]]; M[i,i]=(w,1.); M[i+k,i+k]=(w,1.)
                for j in range(i+1,k):
                    r,q=K.W[c[i],c[j]]; M[i,j]=(r,1.);M[i+k,j+k]=(r,1.)
                    M[i,j+k]=(q,1.); M[j,i+k]=(q,-1.)     # -Im(X)_ij = +wq (i<j)
            K.psd.append((2*k,M))
    return max(map(len,mx))
def relax2(K,lo,hi,feas=False,verbose=False,tl=900,fix={}):
    use=[v for v in range(K.n) if v not in K.volt]; ix={v:k for k,v in enumerate(use)}; n=len(use); c=np.zeros(n);Q=np.zeros(n);c0=0
    if not feas:
        for t,v in K.obj.items():
            if t==(): c0=v
            elif len(t)==1: c[ix[t[0]]]+=v
            else: Q[ix[t[0]]]+=v
    osc=max(1.,np.abs(c).max()/10) if not feas else 1.
    I,J,V,b,KK=[],[],[],[],[]; r=0
    def row(l,rh,s=1.):
        nonlocal r
        for v,x in l.items(): I.append(r);J.append(ix[v]);V.append(x*s)
        b.append(rh*s); r+=1
    eqm=[];inm=[]
    for k,(l,a,z) in enumerate(K.L):
        if a==z: sc=1/max(map(abs,l.values())); eqm.append((k,sc)); row(l,a,sc)
    fs={v for v in use if lo[v]==hi[v]}
    for v in fs: row({v:1.},lo[v])
    KK.append(clarabel.ZeroConeT(r)); ne=r
    for k,(l,a,z) in enumerate(K.L):
        if a!=z:
            sc=1/max(map(abs,l.values()))
            if z<INF: inm.append((k,sc)); row(l,z,sc)
            if a>-INF: inm.append((k,-sc)); row(l,a,-sc)
    for v in use:
        if v in fs: continue
        if hi[v]<INF: row({v:1.},hi[v])
        if lo[v]>-INF: row({v:1.},lo[v],-1.)
    KK.append(clarabel.NonnegativeConeT(r-ne))
    ds=[]
    for vs,S in K.disc:
        ds.append(r); b.append(S);r+=1
        for v in vs: row({v:-1.},0.)
        KK.append(clarabel.SecondOrderConeT(1+len(vs)))
    cs=[]
    for vs,i,j in K.cones:
        cs.append(r); row({i:-1.,j:-1.},0.);row({i:-1.,j:1.},0.)
        for v in vs: row({v:-2.},0.)
        KK.append(clarabel.SecondOrderConeT(2+len(vs)))
    ps=[]; s2=math.sqrt(2)
    for d,M in K.psd:
        ps.append(r)
        for q in range(d):
            for p in range(q+1):
                e=M.get((p,q))
                if e: row({e[0]:-e[1]*(1. if p==q else s2)},0.)
                else: b.append(0.);r+=1
        KK.append(clarabel.PSDTriangleConeT(d))
    A=sp.csc_matrix((V,(I,J)),shape=(r,n)); s=clarabel.DefaultSettings(); s.verbose=verbose; s.time_limit=tl
    R=clarabel.DefaultSolver(sp.diags(2*Q/osc).tocsc(),c/osc,A,np.array(b),KK,s).solve(); z=np.array(R.z)*osc
    y=np.zeros(len(K.L))
    for (k,sc),q in zip(eqm,z): y[k]-=q*sc
    for (k,sc),q in zip(inm,z[ne:]): y[k]-=q*sc
    lam=([(z[q]+z[q+1],z[q]-z[q+1],2*z[q+2:q+2+len(vs)]) for q,(vs,_,_) in zip(cs,K.cones)],[z[q+1:q+1+len(vs)] for q,(vs,_) in zip(ds,K.disc)]); Zs=[]
    for (d,M),o in zip(K.psd,ps):
        S=np.zeros((d,d)); k=o
        for q in range(d):
            for p in range(q+1): S[p,q]=S[q,p]=z[k]/(1. if p==q else s2); k+=1
        Zs.append(S)
    xs=np.full(K.n,np.nan); xs[use]=R.x
    return str(R.status),osc*R.obj_val+c0,y,lam,Zs,xs
def check2(K,lo,hi,y,lam,Zs,feas=False,parts=None):
    r=np.zeros(K.n);B=[];quad={}
    if not feas:
        for t,v in K.obj.items():
            if t==(): B.append(v)
            elif len(t)==1: r[t[0]]+=v
            else: quad[t[0]]=quad.get(t[0],0)+v
    for (l,a,z),m in zip(K.L,y):
        rh=a if m>0 else z
        if m==0 or not math.isfinite(rh): continue
        B.append(m*rh)
        for v,x in l.items(): r[v]-=m*x
    for (d,M),S in zip(K.psd,Zs):
        w,U=np.linalg.eigh(S); w=np.clip(w,0,None); S=(U*w)@U.T; S=(S+S.T)/2
        # tiny shift makes S numerically PSD beyond doubt
        S[np.diag_indices(d)]+=1e-14*max(1e-300,w.max())*d
        for (p,q),(v,s) in M.items(): r[v]-=S[p,q]*s*(1 if p==q else 2)
    for (vs,i,j),(a,b,d) in zip(K.cones,lam[0]):      # subtract a*wi+b*wj+d.v >=0, valid iff a,b>=0 and |d|^2<=4ab
        a,b=max(a,0.),max(b,0.); R=np.array([r[v] for v in vs]); m=np.linalg.norm(R)
        if m==0: continue
        f=m/(2*math.sqrt(a*b)) if a*b>0 else INF
        if f<=1+1e-4: f=max(f,1e-3); r[i]-=a*f;r[j]-=b*f; r[vs]=0.; continue
        nd=np.linalg.norm(d); g=2*math.sqrt(a*b)*(1-1e-14)
        if nd>g: d=d*(g/nd) if nd>0 else d
        r[i]-=a;r[j]-=b; r[vs]=R-d
    for (vs,S),d in zip(K.disc,lam[1]):
        R=np.array([r[v] for v in vs]); L_=np.array([lo[v] for v in vs]); H_=np.array([hi[v] for v in vs])
        B.append(max(-S*np.linalg.norm(e)*(1+1e-15)+float(np.minimum((R-e)*L_,(R-e)*H_).sum()) for e in (d,R,0*R,np.where(np.abs(R-d)<1e-3*np.linalg.norm(R),R,d)))); r[vs]=0.
    for v in range(K.n):
        if v in quad: q=quad[v]; x=min(max(-r[v]/(2*q),lo[v]),hi[v]); t=q*x*x+r[v]*x
        elif r[v]: assert v not in K.volt; t=min(r[v]*lo[v],r[v]*hi[v])
        else: continue
        B.append(t)
        if parts is not None: parts[v]=(r[v],t)
    s=math.fsum(B); return s-1e-12*math.fsum(abs(b) for b in B)
def run(nm,mode,verbose=False):
    t=time.time(); P=read(nm); K=canon2(P); mc=2
    if mode=='sdp': mc=sdp(K)
    else: soc(K)
    lo,hi=tighten(K); st,val,y,lam,Zs,xs=relax2(K,lo,hi,verbose=verbose); inf='nfeasible' in st
    lb=check2(K,lo,hi,y,lam,Zs,feas=inf); return P,K,lo,hi,st,val,(y,lam,Zs,xs),lb,inf,mc,time.time()-t
if __name__=='__main__':
    T=table().set_index('name'); mode=sys.argv[1]
    for nm in sys.argv[2:]:
        try: P,K,lo,hi,st,val,D,lb,inf,mc,t=run(nm,mode)
        except Exception as e: print(nm,'ERR',repr(e)[:200],flush=True); continue
        pb=T.primalbound[nm]
        print(nm,mode,st,'%.1fs'%t,'clique',mc,('INFEASIBLE margin %.4g'%lb) if inf else 'relax %.6f CHECKED %.6f'%(val,lb),'listed',T.dualbound[nm],pb,'' if inf else 'gap %.4f%%'%(100*(pb-lb)/abs(lb)),flush=True)
        json.dump(dict(name=nm,mode=mode,status=st,relax=None if val!=val else val,bound=lb,infeasible=bool(inf),listed=T.dualbound[nm],primal=T.primalbound[nm]),open(f'{ROOT}/runs/pf2_{nm}.{mode}.json','w'))
