"""Inputs of the proof, re-derived by weak duality in exact rational arithmetic (the LP solver only proposes multipliers).
1. cost.f = -pi.u + d.f + pi.(u-Mf) with d>=0, pi>=0 : reference value LB (exact)
2. every range used (largest and smallest flow, least pooled flow per terminal) holds for all relaxed solutions with loss<=EPS
chkin.py EPS"""
import sys; from fractions import Fraction as Fr
from bbc import *
eps=float(sys.argv[1]); p=Prob(eps); g,a=p.g,p.a; n=g.n; M=g.M.tocsc(); nM=M.shape[0]; t0=time.time()
def pi_full():
    z=np.zeros(nM); z[p.keep[p.jp]]=p.pk; return z
pi=pi_full(); cols=[[(int(M.indices[k]),Fr(float(M.data[k]))) for k in range(M.indptr[j],M.indptr[j+1])] for j in range(n)]; c=[Fr(float(v)) for v in g.c]; u=[Fr(float(v)) for v in g.u]; P=[Fr(float(v)) for v in pi]; U=[Fr(float(min(a.D['su'][g.P[j][0]],a.D['tu'][g.P[j][1]]))) for j in range(n)]
assert all(v>=0 for v in P)
d=[c[j]+sum(v*P[r] for r,v in cols[j]) for j in range(n)]; neg=sum(-x*U[j] for j,x in enumerate(d) if x<0); base=-sum(P[r]*u[r] for r in range(nM)); LBx=base-neg
print('1. exact reference value',float(base),'correction for negative reduced costs %.3e'%float(neg),'LB used by the programs',LB,'difference exact-LB %.3e'%float(LBx-Fr(LB)),flush=True)
dd=[float(max(x,0)) for x in d]; df=np.abs(np.array(dd)-p.d).max(); print('   reduced costs: largest difference to the ones used %.2e'%df)
# loss = d.f + pi.(u-Mf).  For mu>=0 and kappa>=-mu*pi:  v.f <= kappa.u + mu*e + sum_j max(0,(v-M'kappa-mu*d)_j)*U_j  for all f>=0, Mf<=u, loss<=e.   Evaluated in rational arithmetic.
CL=Fr(str(float(sys.argv[2]))) if len(sys.argv)>2 else Fr(eps)          # claimed loss (at most EPS)
H=g.lp(eps); e_=CL+neg
def ub(v,sc=1.):
    H.changeColsCost(n,np.arange(n,dtype=np.int32),-v); H.run(); y=np.array(H.getSolution().row_dual); lam=np.maximum(-y[:nM],0.); mu=Fr(max(-float(y[nM]),0.)); K={}
    for r in np.where((lam>0)|(pi>0))[0]:
        k=Fr(float(lam[r]))*Fr(sc)-mu*P[r]; k=k.limit_denominator(10**12 if sc==1. else 10**18); k=max(k,-mu*P[r])
        if k: K[int(r)]=k
    t=sum(k*u[r] for r,k in K.items())+mu*e_
    for j in range(n):
        x=Fr(float(v[j]))-mu*d[j]
        for r,w in cols[j]:
            if r in K: x-=w*K[r]
        if x>0: t+=x*U[j]
    return float(t)+1e-12
bad=0; mx=ml=-1e9
for k in range(n):
    e=np.zeros(n); e[k]=1.; h=ub(e); used=p.R[k][1]+1e-6 if p.R[k][1]>1e-9 else 1e-9; assert (p.hi[g.P[k]] if k<g.nf else p.uz[k-g.nf])==(used if used>1e-9 else 0.)
    mx=max(mx,h-used)
    if h>used and used<=1e-9:          # a flow that is zero in every relaxed solution: the solver's multipliers are rounded, a larger objective makes the rounding relatively smaller
        hs=[(ub(e*z)/z,z) for z in (1e2,1e3,1e4,1e5,1e6)]; print('   flow',k,g.P[k] if k<g.nf else ('direct',k-g.nf),'used',used,'guaranteed %.2e, with objectives 1e2..1e6 times as large'%h,['%.2e'%q[0] for q in hs]); h=min(h,min(hs)[0])
    if h>used+0: bad+=1
    if k<g.nf and p.lo[g.P[k]]>.05:
        l=-ub(-e); ml=max(ml,p.lo[g.P[k]]-l); bad+=l<p.lo[g.P[k]]
print('2. ranges: checked',n,'flows, violations',bad,'largest excess of the guaranteed value over the used one: upper %.2e, lower %.2e'%(mx,ml),'%.0fs'%(time.time()-t0),flush=True)
for t,b in p.Tl.items():
    v=np.array([-1. if k<g.nf and g.P[k][1]==t else 0. for k in range(n)]); l=-ub(v)
    if l<b: bad+=1; print('   terminal',t,'used',b,'guaranteed',l)
print('3. terminals checked',len(p.Tl),'violations in total',bad)
