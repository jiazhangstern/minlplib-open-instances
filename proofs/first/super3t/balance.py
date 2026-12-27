"""balance.py NPATTERNS SEED : checks the algebra behind the bound of super3t for random feasible on/off patterns of the 44 binaries.
For a pattern, all equations that become linear are used to draw random points; at these points the energy balance of the plant and
the four species balances of the flue gas must be fixed linear combinations of the remaining bilinear equations of the model
(least squares for the multipliers; an identity of polynomials that holds at more random points than there are multipliers)."""
import sys,math,numpy as np; sys.path[:0]=[__file__.rsplit('/',1)[0]+'/../densitymod' if '/' in __file__ else '../densitymod']
from nl import *; import pyscipopt as ps
P=read('super3t'); I={P.vn[j]:j for j in range(P.n)}; B=[j for j in P.int]; BS=set(B); num=lambda v:float(v)
def triv(e): return not e or (e[0]=='n' and float(e[1])==0)
def ops(e,S):
    if e[0] in('n','v'): return S
    S.add(e[0]); [ops(t,S) for t in e[1:]]; return S
LIN=[k for k in range(P.m) if triv(P.con[k])]; NL=[k for k in range(P.m) if not triv(P.con[k])]
QUA=[k for k in NL if not ops(P.con[k],set())&{'log','^','/'} and P.cl[k]==P.cu[k]]
PB=[k for k in LIN if all(j in BS for j,c in P.J[k].items() if c)]
def pattern(rng,fix={}):
    m=ps.Model(); m.hideOutput(); z={j:m.addVar(vtype='B') for j in B}
    for k in PB:
        e=ps.quicksum(float(c)*z[j] for j,c in P.J[k].items() if c)
        if P.cl[k]>-1e20: m.addCons(e>=float(P.cl[k]))
        if P.cu[k]<1e20: m.addCons(e<=float(P.cu[k]))
    for n,v in fix.items(): m.addCons(z[I[n]]==v)
    m.setObjective(ps.quicksum(float(rng.normal())*z[j] for j in B)); m.optimize(); return {j:round(m.getVal(z[j])) for j in B}
def lin(e,fx):
    """e as (constant, {j: coefficient}) once the variables in fx are fixed; None if it is not linear"""
    o=e[0]
    if o=='n': return float(e[1]),{}
    if o=='v': return (fx[e[1]],{}) if e[1] in fx else (0.,{e[1]:1.})
    a=[lin(t,fx) for t in e[1:]]
    if any(t is None for t in a):
        return (0.,{}) if o=='*' and any(t is not None and not t[1] and t[0]==0 for t in a) else None
    if o in('+','-','neg'):
        sg=[1.]*len(a) if o=='+' else [1.,-1.] if o=='-' else [-1.]; d={}
        for q,(k,z) in zip(sg,a):
            for j,v in z.items(): d[j]=d.get(j,0.)+q*v
        return math.fsum(q*t[0] for q,t in zip(sg,a)),d
    if o=='*':
        if a[0][1] and a[1][1]: return None
        u,v=(a[0],a[1]) if not a[0][1] else (a[1],a[0]); return u[0]*v[0],({j:u[0]*q for j,q in v[1].items()} if u[0] else {})
    if any(t[1] for t in a): return None
    return ev((o,)+tuple(('n',t[0]) for t in a),None,P),{}
def equalities(b):
    """linear equations among the continuous variables for the pattern b, with fixed values carried through the products"""
    fx={j:float(b[j]) for j in B}
    for _ in range(12):
        D={}
        for j in range(P.n):
            if j not in BS: D[((j,1.),)]=[float(P.lb[j]),float(P.ub[j])]
        for k in range(P.m):
            z=lin(P.con[k],fx) if P.con[k] else (0.,{})
            if z is None: continue
            d=dict(z[1]); s=z[0]
            for j,c in P.J[k].items():
                if c:
                    if j in fx: s+=float(c)*fx[j]
                    else: d[j]=d.get(j,0.)+float(c)
            r=tuple(sorted((j,c) for j,c in d.items() if abs(c)>1e-15))
            if not r: continue
            q=r[0][1]; t=tuple((j,round(c/q,13)) for j,c in r); lo,hi=(float(P.cl[k])-s)/q,(float(P.cu[k])-s)/q
            if q<0: lo,hi=hi,lo
            a=D.setdefault(t,[-math.inf,math.inf]); a[0]=max(a[0],lo); a[1]=min(a[1],hi)
        E=[(t,a[0]) for t,a in D.items() if a[1]-a[0]<1e-9]; new={t[0][0]:v for t,v in E if len(t)==1 and t[0][0] not in fx}
        if not new: break
        fx.update(new)
    E.append((((I['x758'],1.),(I['x786'],-1.)),0.))      # c99 and c108: the same function of (.98*x746, x560) and (.98*x777, x560), x746 = x124 = x777
    return [(t,v) for t,v in E if len(t)>1]+[(((j,1.),),v) for j,v in fx.items() if j not in BS]
if __name__=='__main__':
    rng=np.random.default_rng(int(sys.argv[2])); print('linear rows',len(LIN),'nonlinear',len(NL),'bilinear',len(QUA),'pure binary',len(PB)); worst=0
    for t in range(int(sys.argv[1])):
        b=pattern(rng); E=equalities(b); C=[j for j in range(P.n) if j not in BS]; pos={j:i for i,j in enumerate(C)}; M=np.zeros((len(E),len(C))); r=np.zeros(len(E))
        for i,(row,v) in enumerate(E):
            for j,c in row: M[i,pos[j]]=c
            r[i]=v
        U,S,Vt=np.linalg.svd(M,full_matrices=True); rk=int((S>1e-9*S[0]).sum()); x0=Vt[:rk].T@((U[:,:rk].T@r)/S[:rk]); res=abs(M@x0-r).max(); N=Vt[rk:].T
        K=len(QUA)+60; R=np.zeros((K,len(QUA))); T=np.zeros((K,5)); G=lambda k:x[I['x%d'%k]]
        for q in range(K):
            y=x0+N@(N.T@(rng.normal(size=len(C))*3)); x=[0.]*P.n
            for j in C: x[j]=float(y[pos[j]])
            for j in B: x[j]=float(b[j])
            for i,k in enumerate(QUA): R[q,i]=activity(P,k,x)-float(P.cl[k])
            n=G(203)+G(555)+G(556); w=G(278)+G(621)*b[I['b511']]; a=G(537)
            T[q]=[G(1056)-(-50-5.00653518892856*a-(74.8772275008101+.02*802.361)*n+G(278)*G(506)+G(621)*b[I['b511']]*G(622)-G(281)*G(426)-7.87303533490899*G(1028)-G(596)*(G(599)-G(605))),
                  G(281)*G(384)-20.59*a+200*n,G(281)*G(385)-77.48*a,G(281)*G(386)-1.9*a-200*n-100*w,G(281)*G(387)-.03*a-100*n]
        R=R[:,abs(R).max(0)>1e-7]
        sc=abs(R).max(0)+1e-300; lam,*_=np.linalg.lstsq(R/sc,T,rcond=1e-10); e=(abs(R/sc@lam-T).max(0)/abs(T).max(0)).max(); worst=max(worst,e)
        if t<3 or e>1e-9: print(t,'equations',len(E),'rank',rk,'consistent',res,'relative error of the balance %.2e'%e,'on:',' '.join(P.vn[j] for j in B if b[j]),flush=True)
    print('patterns',sys.argv[1],'largest relative error %.2e'%worst)
