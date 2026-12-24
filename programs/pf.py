import sys,time,json,itertools; from nl import *
import scipy.sparse as sp, clarabel
INF=math.inf
class C: pass
def canon(P):
    """linear rows over X=(original vars + W vars); discs; hyperbolic cones |v|^2<=a*b; z = switch vars"""
    K=C(); K.n=P.n; K.lo=list(map(float,P.lb)); K.hi=list(map(float,P.ub)); K.L=[]; K.disc=[]; K.cones=[]; K.z=set(P.int); K.name=P.name
    polys=[full_poly(P,k) for k in range(P.m)]; Z=K.z
    def new(l,h): K.lo.append(l);K.hi.append(h);K.n+=1;return K.n-1
    pair={}; vb={}; rest=[]
    volt={v for p in polys for t in p if len([u for u in t if u not in Z])==2 and len(set(t))>1 for v in t if v not in Z}
    for k,p in enumerate(polys):
        sq=[t for t in p if len(t)==2]
        if sq and all(a==b and a in volt for a,b in sq) and len(sq)==len([t for t in p if t]):
            s=tuple(sorted(a for a,b in sq)); assert len(s)==2 and len(set(p[t] for t in sq))==1; c=p[sq[0]]; assert c>0
            for v in s: assert pair.setdefault(v,s)==s
            l,h=vb.get(s,(0.,INF)); vb[s]=(max(l,P.cl[k]/c),min(h,P.cu[k]/c))
        else: rest.append(k)
    assert volt==set(pair),(len(volt),len(pair))
    K.volt=volt; K.bus={s:new(*vb[s]) for s in sorted(vb)}; W={}; sw={}
    def cross(i,j):
        if (i,j) not in W:
            m=math.sqrt(K.hi[K.bus[i]]*K.hi[K.bus[j]]); W[i,j]=(new(-m,m),new(-m,m)); K.cones.append(([W[i,j][0],W[i,j][1]],K.bus[i],K.bus[j]))
        return W[i,j]
    def scross(z,i,j):
        if z not in sw:
            hi,hj=K.hi[K.bus[i]],K.hi[K.bus[j]]; li,lj=K.lo[K.bus[i]],K.lo[K.bus[j]]; m=math.sqrt(hi*hj)
            a,b,r,q=new(0,hi),new(0,hj),new(-m,m),new(-m,m); sw[z]=((i,j),a,b,r,q); K.cones.append(([r,q],a,b))
            for w,W0,l,h in ((a,K.bus[i],li,hi),(b,K.bus[j],lj,hj)):
                K.L.append(({w:1.,z:-h},-INF,0.)); K.L.append(({w:1.,z:-l},0.,INF))          # l z<=w<=h z
                K.L.append(({W0:1.,w:-1.,z:h},-INF,h)); K.L.append(({W0:1.,w:-1.,z:l},l,INF)) # l(1-z)<=W-w<=h(1-z)
            for w in (r,q): K.L.append(({w:1.,z:-m},-INF,0.)); K.L.append(({w:1.,z:m},0.,INF))
        assert sw[z][0]==(i,j); return sw[z][1:]
    for k in rest:
        p=polys[k]; vt={t:c for t,c in p.items() if any(v in volt for v in t) and len(t)>1}; l={t[0]:c for t,c in p.items() if len(t)==1 and t[0] not in volt}
        lv=[t for t in p if len(t)==1 and t[0] in volt]; q={t:c for t,c in p.items() if len(t)==2 and t not in vt}
        if lv: assert not l and not vt and P.cl[k]==P.cu[k]==0; continue        # angle reference: dropping it is a relaxation
        if q: # disc
            assert not vt and not l and all(a==b for a,b in q) and len(set(q.values()))==1 and P.cl[k]==-INF; K.disc.append(([a for a,_ in q],math.sqrt(P.cu[k]/next(iter(q.values()))))); continue
        if vt:
            zs={v for t in vt for v in t if v in Z}; assert len(zs)<=1; z=zs.pop() if zs else None
            if z is not None: assert all(z in t for t in vt)
            m={tuple(v for v in t if v!=z):c for t,c in vt.items()}; bs=sorted({pair[v] for t in m for v in t}); acc={}
            for (a,b),c in m.items():
                s,t=pair[a],pair[b]; x=s.index(a); y=t.index(b)
                if s>t: s,t,x,y=t,s,y,x
                acc.setdefault((s,t),{})[x,y]=acc.setdefault((s,t),{}).get((x,y),0)+c
            if z is not None: assert len(bs)==2; A=scross(z,*bs)
            for (s,t),M in acc.items():
                if s==t:
                    assert abs(M.get((0,0),0)-M.get((1,1),0))<1e-9*abs(M.get((0,0),1)) and abs(M.get((0,1),0))+abs(M.get((1,0),0))==0
                    c=M[0,0]; w=K.bus[s] if z is None else A[bs.index(s)]; l[w]=l.get(w,0)+c; K.eps=max(getattr(K,'eps',0),abs(M[0,0]-M[1,1]))
                else:
                    re,im=M.get((0,0),0.),M.get((0,1),0.); assert abs(re-M.get((1,1),0.))<1e-9*(1+abs(re)) and abs(im+M.get((1,0),0.))<1e-9*(1+abs(im)),M
                    K.eps=max(getattr(K,'eps',0),abs(re-M.get((1,1),0.)),abs(im+M.get((1,0),0.)))
                    r,q_=cross(s,t) if z is None else A[2:]; l[r]=l.get(r,0)+re; l[q_]=l.get(q_,0)+im   # wi = e_s f_t - f_s e_t
        l={v:c for v,c in l.items() if c}
        if len(l)==1:
            (v,c),=l.items(); a,b=P.cl[k]/c,P.cu[k]/c; a,b=(a,b) if c>0 else (b,a); K.lo[v]=max(K.lo[v],a); K.hi[v]=min(K.hi[v],b); continue
        K.L.append((l,P.cl[k],P.cu[k]))
    K.obj=full_poly(P); assert P.sense=='min'
    return K
def tighten(K,passes=8):
    lo,hi=np.array(K.lo),np.array(K.hi)
    for vs,S in K.disc:
        for v in vs: lo[v]=max(lo[v],-S);hi[v]=min(hi[v],S)
    for v in K.z: lo[v]=max(lo[v],0);hi[v]=min(hi[v],1)
    for _ in range(passes):
        ch=0
        for l,c0,c1 in K.L:
            it=list(l.items()); mn=[c*lo[v] if c>0 else c*hi[v] for v,c in it]; mx=[c*hi[v] if c>0 else c*lo[v] for v,c in it]
            nmn=sum(x==-INF for x in mn); nmx=sum(x==INF for x in mx)
            if nmn>1 and nmx>1: continue
            smn=sum(x for x in mn if x>-INF); smx=sum(x for x in mx if x<INF)
            for (v,c),a,b in zip(it,mn,mx):
                for t,up in ((((c1-(smn-(a if a>-INF else 0)))/c) if c1<INF and nmn-(a==-INF)==0 else None,c>0),(((c0-(smx-(b if b<INF else 0)))/c) if c0>-INF and nmx-(b==INF)==0 else None,c<0)):
                    if t is None: continue
                    t+=1e-9*(1+abs(t))*(1 if up else -1)
                    if up and t<hi[v]-1e-7*(1+abs(t)): hi[v]=t;ch+=1
                    if not up and t>lo[v]+1e-7*(1+abs(t)): lo[v]=t;ch+=1
        if not ch: break
    return lo,hi
def relax(K,lo,hi,verbose=False,feas=False,tl=600):
    use=[v for v in range(K.n) if v not in K.volt]; ix={v:k for k,v in enumerate(use)}; n=len(use); c=np.zeros(n);Q=np.zeros(n);c0=0
    if not feas:
        for t,v in K.obj.items():
            if t==(): c0=v
            elif len(t)==1: c[ix[t[0]]]+=v
            else: assert t[0]==t[1]; Q[ix[t[0]]]+=v
    osc=max(1.,np.abs(c).max()) if not feas else 1.
    I,J,V,b,KK=[],[],[],[],[]; r=0; eqm=[]; inm=[]
    def row(l,rh,s=1.):
        nonlocal r
        for v,x in l.items(): I.append(r);J.append(ix[v]);V.append(x*s)
        b.append(rh*s); r+=1
    for k,(l,a,z) in enumerate(K.L):
        if a==z: sc=1/max(map(abs,l.values())); eqm.append((k,sc)); row(l,a,sc)
    fx=[v for v in use if lo[v]==hi[v]]
    for v in fx: row({v:1.},lo[v])
    KK.append(clarabel.ZeroConeT(r)); ne=r
    for k,(l,a,z) in enumerate(K.L):
        if a!=z:
            sc=1/max(map(abs,l.values()))
            if z<INF: inm.append((k,sc)); row(l,z,sc)
            if a>-INF: inm.append((k,-sc)); row(l,a,-sc)
    fs=set(fx)
    for v in use:
        if v in fs: continue
        if hi[v]<INF: row({v:1.},hi[v])
        if lo[v]>-INF: row({v:1.},lo[v],-1.)
    KK.append(clarabel.NonnegativeConeT(r-ne))
    for vs,S in K.disc:
        b.append(S);r+=1
        for v in vs: row({v:-1.},0.)
        KK.append(clarabel.SecondOrderConeT(1+len(vs)))
    cs=[]
    for vs,i,j in K.cones:
        cs.append(r); row({i:-1.,j:-1.},0.);row({i:-1.,j:1.},0.)
        for v in vs: row({v:-2.},0.)
        KK.append(clarabel.SecondOrderConeT(2+len(vs)))
    A=sp.csc_matrix((V,(I,J)),shape=(r,n)); s=clarabel.DefaultSettings(); s.verbose=verbose; s.time_limit=tl
    R=clarabel.DefaultSolver(sp.diags(2*Q/osc).tocsc(),c/osc,A,np.array(b),KK,s).solve(); z=np.array(R.z)*osc
    y=np.zeros(len(K.L))
    for (k,sc),q in zip(eqm,z): y[k]-=q*sc
    for (k,sc),q in zip(inm,z[ne:]): y[k]-=q*sc
    lam=[(z[q]+z[q+1],z[q]-z[q+1]) for q in cs]; xs=np.full(K.n,np.nan); xs[use]=R.x
    return str(R.status),osc*R.obj_val+c0,y,lam,xs
def check(K,lo,hi,y,lam,feas=False):
    r=np.zeros(K.n);B=[];quad={}
    if not feas:
        for t,v in K.obj.items():
            if t==(): B.append(v)
            elif len(t)==1: r[t[0]]+=v
            else: quad[t[0]]=quad.get(t[0],0)+v
    for (l,a,z),m in zip(K.L,y):
        if m==0: continue
        rh=a if m>0 else z                 # l'x>=a uses m>0 ; l'x<=z uses m<0 ; equality either
        if not math.isfinite(rh): continue
        B.append(m*rh)
        for v,x in l.items(): r[v]-=m*x
    for (vs,i,j),(a,b) in zip(K.cones,lam):
        m=math.sqrt(sum(r[v]**2 for v in vs))
        if m==0: continue
        a,b=max(a,1e-300),max(b,1e-300); f=m/(2*math.sqrt(a*b))
        if f>1.02 or f!=f:
            if a<1e-9*m or b<1e-9*m or f>1e3: a=b=m/2; f=1.
            else:
                for v in vs: q=r[v]*(1-1/f); B.append(min(q*lo[v],q*hi[v])); r[v]/=f
                f=1.
        r[i]-=a*f;r[j]-=b*f
        for v in vs: r[v]=0.
    for vs,S in K.disc:
        B.append(max(-S*math.sqrt(sum(r[v]**2 for v in vs)),sum(min(r[v]*lo[v],r[v]*hi[v]) for v in vs)))
        for v in vs: r[v]=0.
    for v in range(K.n):
        if v in quad: q=quad[v]; x=min(max(-r[v]/(2*q),lo[v]),hi[v]); B.append(q*x*x+r[v]*x)
        elif r[v]: assert v not in K.volt; B.append(min(r[v]*lo[v],r[v]*hi[v]))
    s=math.fsum(B); return s-1e-12*math.fsum(abs(b) for b in B)
if __name__=='__main__':
    T=table().set_index('name')
    for nm in sys.argv[1:]:
        t=time.time(); P=read(nm); K=canon(P); lo,hi=tighten(K); st,val,y,lam,xs=relax(K,lo,hi)
        fe=''
        if 'nfeasible' in st: fe=' INFEASIBILITY margin %.3g'%check(K,lo,hi,y,lam,True); lb=np.nan
        else: lb=check(K,lo,hi,y,lam)
        pb=T.primalbound[nm]; print(nm,st,'%.1fs'%(time.time()-t),'relax',val,'CHECKED',lb,fe,'listed',T.dualbound[nm],pb,'gap %.3f%%'%(100*(pb-lb)/abs(lb)),'eps',getattr(K,'eps',0),'unb',sum(1 for v in range(K.n) if v not in K.volt and not(np.isfinite(lo[v]) and np.isfinite(hi[v]))),flush=True)
