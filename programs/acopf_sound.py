"""soundness: published feasible points must satisfy every constraint of the acopf relaxation (it lives in the model's own variable space, so no lifting is needed)."""
import acopf,sys; from pf2 import *
nm=sys.argv[1]; P,L,disc,diag,cones,volt,obj=acopf.load(nm); lo,hi=acopf.implied(P,L,disc,diag,cones,volt,passes=20)
sols=readsol(nm); assert sols,'no published point'
for f,d in sols.items():
    x=np.array(solx(P,d)); w=dict(row=0.,disc=0.,cone=0.,box=0.)
    for l,a,z in L:
        s=sum(c*x[v] for v,c in l.items()); t=1+sum(abs(c*x[v]) for v,c in l.items()); w['row']=max(w['row'],(a-s)/t if np.isfinite(a) else 0,(s-z)/t if np.isfinite(z) else 0)
    for vs,S in disc: w['disc']=max(w['disc'],(math.hypot(*x[list(vs)])-S)/(1+S))
    for vs,i,j in cones: q=sum(x[k]**2 for k in vs); w['cone']=max(w['cone'],(q-x[i]*x[j])/(1+q))
    o=[v for v in range(P.n) if v not in volt]; w['box']=max(max(lo[v]-x[v],x[v]-hi[v])/(1+abs(x[v])) for v in o)
    print(nm,f,'obj',objective(P,x),'model viol %.1e'%violation(P,x),'relaxation viol',{k:'%.1e'%v for k,v in w.items()},flush=True)
