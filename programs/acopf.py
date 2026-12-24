import sys,time,json; from nl import *
import scipy.sparse as sp, clarabel
def load(name):
    P=read(name); L=[];disc=[];diag={};prod=[]
    for k in range(P.m):
        p=full_poly(P,k); q={t:c for t,c in p.items() if len(t)==2}; l={t[0]:c for t,c in p.items() if len(t)==1}
        if not q: L.append((l,P.cl[k],P.cu[k])); continue
        eq=P.cl[k]==P.cu[k]
        if not eq:   # p^2+q^2<=S^2
            assert not l and len(q)<=2 and all(a==b and c>0 for (a,b),c in q.items()) and P.cl[k]==-math.inf
            cs=set(q.values()); assert len(cs)==1; disc.append(([a for (a,b) in q],math.sqrt(P.cu[k]/cs.pop()))); continue
        (a,ca),=l.items(); assert P.cl[k]==0; q={t:-c/ca for t,c in q.items()}   # a = sum q
        if all(i==j for i,j in q): assert all(abs(c-1)<1e-15 for c in q.values()); diag[frozenset(i for i,_ in q)]=a
        else: prod.append((a,q))
    pair={}
    for s in diag:
        for v in s: assert v not in pair; pair[v]=s
    E={}
    for a,q in prod:
        us=sorted({pair[v] for t in q for v in t},key=sorted); assert len(us)==2; i,j=us
        E.setdefault((i,j),[]).append((a,q))
    cones=[]   # (var list, wi, wj): sum var^2 <= wi*wj
    for (i,j),lst in E.items():
        rep={}; uniq=[]                       # parallel branches: identical (or negated) product sums are the same quantity
        for a,q in lst:
            f=frozenset(q.items()); g=frozenset((t,-c) for t,c in q.items())
            if f in rep: L.append(({a:1.0,rep[f]:-1.0},0.0,0.0))
            elif g in rep: L.append(({a:1.0,rep[g]:1.0},0.0,0.0))
            else: rep[f]=a; uniq.append((a,q))
        lst=uniq
        ok=False
        if len(lst)==2:
            m=[]
            fi=sorted(i); fj=sorted(j); ok=True; M=np.zeros((2,len(fi),len(fj)))
            for r,(a,q) in enumerate(lst):
                for (u,v),c in q.items():
                    if u in i: M[r,fi.index(u),fj.index(v)]+=c
                    else: M[r,fi.index(v),fj.index(u)]+=c
            # validity of a_1^2+a_2^2 <= |x_i|^2|x_j|^2 : check the 2 bilinear forms are orthogonal rotations: M_1 cos+M_2 sin has norm<=1 for all angles
            th=np.linspace(0,np.pi,61); nr=max(np.linalg.norm(np.cos(t)*M[0]+np.sin(t)*M[1],2) for t in th); ok= nr<=1+1e-12
            # exact structural check
            S=M[0].T@M[0]+0; A0=M[0]@M[0].T; A1=M[1]@M[1].T; X=M[0]@M[1].T+M[1]@M[0].T
            ok=ok and np.allclose(X,0) and np.allclose(A0,A1) and np.linalg.norm(A0,2)<=1+1e-12
        if ok: cones.append(([a for a,_ in lst],diag[i],diag[j]))
        else: raise ValueError(('pair structure',[(P.vn[a],q) for a,q in lst]))
    volt=set(pair); obj=full_poly(P); assert P.sense=='min'
    return P,L,disc,diag,cones,volt,obj
def implied(P,L,disc,diag,cones,volt,passes=6):
    lo,hi=np.array(P.lb,float),np.array(P.ub,float)
    for s,a in diag.items():
        lo[a]=max(lo[a],0); m=[max(lo[v]**2,hi[v]**2) for v in s]; hi[a]=min(hi[a],sum(m))
    for vs,S in disc:
        for v in vs: lo[v]=max(lo[v],-S); hi[v]=min(hi[v],S)
    for vs,i,j in cones:
        M=math.sqrt(hi[i]*hi[j])*(1+1e-12)
        for v in vs: lo[v]=max(lo[v],-M); hi[v]=min(hi[v],M)
    for _ in range(passes):
        ch=0
        for l,c0,c1 in L:
            mn=[(c*lo[v] if c>0 else c*hi[v]) for v,c in l.items()]; mx=[(c*hi[v] if c>0 else c*lo[v]) for v,c in l.items()]
            nmn=sum(x==-math.inf for x in mn); nmx=sum(x==math.inf for x in mx)
            if nmn>1 and nmx>1: continue
            smn=sum(x for x in mn if x>-math.inf); smx=sum(x for x in mx if x<math.inf)
            for (v,c),a,b in zip(l.items(),mn,mx):
                if lo[v]>-math.inf and hi[v]<math.inf: continue
                if c1<math.inf and nmn-(a==-math.inf)==0:   # c*v <= c1 - rest_min
                    t=(c1-(smn-(a if a>-math.inf else 0)))/c; t+=1e-9*(1+abs(t))*(1 if c>0 else -1)
                    if c>0 and t<hi[v]: hi[v]=t; ch+=1
                    if c<0 and t>lo[v]: lo[v]=t; ch+=1
                if c0>-math.inf and nmx-(b==math.inf)==0:
                    t=(c0-(smx-(b if b<math.inf else 0)))/c; t+=1e-9*(1+abs(t))*(-1 if c>0 else 1)
                    if c>0 and t>lo[v]: lo[v]=t; ch+=1
                    if c<0 and t<hi[v]: hi[v]=t; ch+=1
        if not ch: break
    return lo,hi
def solve(name,verbose=False,tl=3000):
    t0=time.time(); P,L,disc,diag,cones,volt,obj=load(name); lo,hi=implied(P,L,disc,diag,cones,volt)
    use=[v for v in range(P.n) if v not in volt]; ix={v:k for k,v in enumerate(use)}; n=len(use)
    c=np.zeros(n); Qd=np.zeros(n); c0=0
    for t,v in obj.items():
        if t==(): c0=v
        elif len(t)==1: c[ix[t[0]]]+=v
        else: assert t[0]==t[1] and v>=0; Qd[ix[t[0]]]+=v
    I,J,V,b=[],[],[],[]; K=[]; r=0
    eq=[(l,a) for l,a,z in L if a==z]; ine=[(l,a,z) for l,a,z in L if a!=z]
    fixed={v for v in use if lo[v]==hi[v]}
    for l,a in eq:
        sc=max(abs(x) for x in l.values())
        for v,x in l.items(): I.append(r);J.append(ix[v]);V.append(x/sc)
        b.append(a/sc); r+=1
    escale=[max(abs(x) for x in l.values()) for l,a in eq]
    for v in sorted(fixed): I.append(r);J.append(ix[v]);V.append(1.);b.append(lo[v]);r+=1
    K.append(clarabel.ZeroConeT(r)); ne=r; iinfo=[]
    for l,a,z in ine:
        sc=max(abs(x) for x in l.values())
        for s,rh in ((1,z),(-1,-a)):
            if abs(rh)<1e300:
                for v,x in l.items(): I.append(r);J.append(ix[v]);V.append(s*x/sc)
                b.append(rh/sc); r+=1; iinfo.append((l,s,rh,sc))
    decl=set(v for v in use if v not in fixed)
    for v in sorted(decl):
        if P.ub[v]<1e300: I.append(r);J.append(ix[v]);V.append(1.);b.append(P.ub[v]);r+=1
        if P.lb[v]>-1e300: I.append(r);J.append(ix[v]);V.append(-1.);b.append(-P.lb[v]);r+=1
    # box implied for w (diag)
    for s,a in diag.items():
        for sgn,rh in ((1,hi[a]),(-1,-lo[a])): I.append(r);J.append(ix[a]);V.append(float(sgn));b.append(rh);r+=1
    K.append(clarabel.NonnegativeConeT(r-ne)); cst=r
    for vs,S in disc:
        b.append(S); r+=1
        for v in vs: I.append(r);J.append(ix[v]);V.append(-1.);b.append(0.);r+=1
        K.append(clarabel.SecondOrderConeT(1+len(vs)))
    cs=[]
    for vs,i,j in cones:   # |(2v, wi-wj)| <= wi+wj
        cs.append(r); I+= [r,r];J+=[ix[i],ix[j]];V+=[-1.,-1.];b.append(0.);r+=1
        I+= [r,r];J+=[ix[i],ix[j]];V+=[-1.,1.];b.append(0.);r+=1
        for v in vs: I.append(r);J.append(ix[v]);V.append(-2.);b.append(0.);r+=1
        K.append(clarabel.SecondOrderConeT(2+len(vs)))
    A=sp.csc_matrix((V,(I,J)),shape=(r,n)); s=clarabel.DefaultSettings(); s.verbose=verbose; s.time_limit=tl; s.max_iter=200
    osc=max(1,np.abs(c).max()); 
    S=clarabel.DefaultSolver(sp.diags(2*Qd/osc).tocsc(),c/osc,A,np.array(b),K,s); R=S.solve(); z=np.array(R.z)*osc
    y=[-z[k]/escale[k] for k in range(len(eq))]       # multipliers: a'x = b
    yi=[-s_*z_/sc for (l,s_,rh,sc),z_ in zip(iinfo,z[ne:ne+len(iinfo)])]
    lam=[]
    for (vs,i,j),q in zip(cones,cs): z0,z1=z[q],z[q+1]; lam.append(((z0+z1),(z0-z1)))
    cert=dict(y=y,yi=yi,lam=lam)
    return P,R,cert,(L,disc,diag,cones,volt,obj,lo,hi,eq,ine),time.time()-t0,osc*R.obj_val+c0
def check(P,cert,data):
    """valid lower bound for ANY multipliers: min over box/disc/cones of the Lagrangian, evaluated in closed form."""
    L,disc,diag,cones,volt,obj,lo,hi,eq,ine=data; r=np.zeros(P.n); quad={}; B=[]
    for t,v in obj.items():
        if t==(): B.append(v)
        elif len(t)==1: r[t[0]]+=v
        else: quad[t[0]]=quad.get(t[0],0)+v
    for (l,a),y in zip(eq,cert['y']):
        B.append(y*a)
        for v,x in l.items(): r[v]-=y*x
    k=0
    for l,a,z in ine:
        for s,rh in ((1,z),(-1,-a)):
            if abs(rh)<1e300:
                y=cert['yi'][k]; k+=1
                if s*y>0: y=0.0          # s*l'x<=rh needs s*y<=0
                B.append(y*s*rh)
                for v,x in l.items(): r[v]-=y*x
    for (vs,i,j),(a,b) in zip(cones,cert['lam']):
        m=math.sqrt(sum(r[v]**2 for v in vs)); a=max(a,0.0); b=max(b,0.0)
        if m==0: continue
        # use r_v fully in the cone: |r| sqrt(wi wj) <= a wi + b wj whenever 4ab>=|r|^2
        if a<=0 or b<=0: a=b=m/2
        f=m/(2*math.sqrt(a*b)); 
        if f>1.05:      # solver multipliers cover only part; leave the rest to the variable boxes
            g=1/f
            for v in vs: 
                q=r[v]*(1-g); B.append(min(q*lo[v],q*hi[v])); r[v]*=g
            f=1.0
        r[i]-=a*f; r[j]-=b*f
        for v in vs: r[v]=0.0
    for vs,S in disc:   # split between disc and box: disc alone is valid
        m=math.sqrt(sum(r[v]**2 for v in vs)); bx=sum(min(r[v]*lo[v],r[v]*hi[v]) for v in vs); B.append(max(-S*m,bx))
        for v in vs: r[v]=0.0
    for v in range(P.n):
        if v in volt: continue
        if v in quad:
            q=quad[v]; x=min(max(-r[v]/(2*q),lo[v]),hi[v]); B.append(q*x*x+r[v]*x); continue
        if r[v]==0: continue
        e=min(r[v]*lo[v],r[v]*hi[v]); 
        B.append(e)
    return math.fsum(B), 1e-13*math.fsum(abs(b) for b in B if abs(b)<1e300)
if __name__=='__main__':
    T=table().set_index('name')
    for nm in sys.argv[1:]:
        P,R,cert,data,t,val=solve(nm); lb,err=check(P,cert,data)
        json.dump({k:(v if k!='lam' else [list(map(float,a)) for a in v]) if k!='y' else list(map(float,v)) for k,v in cert.items()},open(f'{ROOT}/results/{nm}.cert.json','w'))
        print(nm,R.status,'%.0fs'%t,'relax value',val,'CHECKED bound',lb-err,'listed dual',T.dualbound[nm],'primal',T.primalbound[nm],'gap %.3f%%'%(100*(T.primalbound[nm]-lb+err)/(lb-err)),flush=True)
