"""exact rational evaluation of the Lagrangian bound of a semidefinite relaxation.  Every float is taken as an exact rational; each semidefinite multiplier is replaced by an exactly positive semidefinite one (L L^T with rational L)."""
from fractions import Fraction as F; from pf2 import *
def up(x): return F(math.nextafter(x,math.inf))*(1+F(1,10**14))
def exact(K,lo,hi,y,lam,Zs):
    r=[F(0)]*K.n; B=F(0); quad={}
    for t,v in K.obj.items():
        if t==(): B+=F(v)
        elif len(t)==1: r[t[0]]+=F(v)
        else: assert t[0]==t[1] and v>0; quad[t[0]]=quad.get(t[0],F(0))+F(v)
    for (l,a,z),m in zip(K.L,y):
        m=float(m); rh=a if m>0 else z
        if m==0 or not math.isfinite(rh): continue
        m=F(m); B+=m*F(float(rh))
        for v,x in l.items(): r[v]-=m*F(float(x))
    for (d,M),S in zip(K.psd,Zs):
        w,U=np.linalg.eigh(S); Lm=U*np.sqrt(np.clip(w,0,None)); Lr=[[F(round(float(Lm[i,j])*2**60),2**60) for j in range(d)] for i in range(d)]      # S' = L L^T exactly
        for (p,q),(v,s) in M.items(): r[v]-=sum(a*b for a,b in zip(Lr[p],Lr[q]) if a and b)*F(float(s))*(1 if p==q else 2)
    for (vs,i,j),(a,b,d) in zip(K.cones,lam[0]):
        # a*wi+b*wj+d.v >= 0 whenever |v|^2<=wi*wj, if |d|^2<=4ab; take d=current residual when possible
        a,b=F(max(float(a),0.)),F(max(float(b),0.)); R=[r[v] for v in vs]; n2=sum(x*x for x in R)
        if n2==0: continue
        if a*b>0:
            f=up(math.sqrt(float(n2/(4*a*b)))) 
            if f<=1+F(1,10**4):
                f=max(f,F(1,1000)); assert n2<=4*a*b*f*f; r[i]-=a*f; r[j]-=b*f
                for v in vs: r[v]=F(0)
                continue
        d=[F(float(x)) for x in d]; m2=sum(x*x for x in d)
        if m2>4*a*b:
            g=F(math.sqrt(float(4*a*b/m2)))*(1-F(1,10**12)) if a*b>0 else F(0); d=[x*g for x in d]
        assert sum(x*x for x in d)<=4*a*b; r[i]-=a; r[j]-=b
        for v,x in zip(vs,d): r[v]-=x
    for (vs,S),d in zip(K.disc,lam[1]):
        R=[r[v] for v in vs]; best=None; S=F(float(S))
        for e in ([F(float(x)) for x in d],R,[F(0)]*len(R)):
            t=-S*up(math.sqrt(float(sum(x*x for x in e)))) if any(e) else F(0)
            for v,x,c in zip(vs,R,e):
                if x!=c: t+=min((x-c)*F(float(lo[v])),(x-c)*F(float(hi[v])))
            best=t if best is None or t>best else best
        B+=best
        for v in vs: r[v]=F(0)
    for v in range(K.n):
        if v in quad:
            q=quad[v]; x=-r[v]/(2*q); x=min(max(x,F(float(lo[v]))),F(float(hi[v]))) if math.isfinite(lo[v]) and math.isfinite(hi[v]) else x; B+=q*x*x+r[v]*x
        elif r[v]: assert v not in K.volt,v; e=lo[v] if r[v]>0 else hi[v]; assert math.isfinite(e),('free column',v,float(r[v])); B+=r[v]*F(float(e))
    return B
if __name__=='__main__':
    from acopf3 import build,finish; nm=sys.argv[1]; P,K,volt,own,bus,iE=build(nm); lo,hi,mc=finish(P,K,volt,'sdp'); t=time.time(); st,val,y,lam,Zs,xs=relax2(K,lo,hi,tl=3000); a=check2(K,lo,hi,y,lam,Zs); print(st,'solved %.0fs'%(time.time()-t),'floating bound %.8f'%a,flush=True); b=exact(K,lo,hi,y,lam,Zs); xs=[solx(P,z) for z in readsol(nm).values()]; pb=min(objective(P,x) for x in xs)
    print(nm,'EXACT bound %.8f'%float(b),'listed value %.8f'%pb,'gap %.5e'%((pb-float(b))/abs(float(b))),'below 1e-4:',F(pb)-b<=F(1,10**4)*b,'%.0fs'%(time.time()-t))
