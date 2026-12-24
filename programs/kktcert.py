"""Global optimality from a convex Lagrangian.  With multipliers l from Ipopt, L(x)=f(x)+sum l_k (g_k(x)-side_k) is checked to be convex on the bound box by curvature rules applied to every nonlinear expression; then L(x) >= L(y)+grad L(y).(x-y) gives a lower bound over the box (no KKT exactness needed)."""
import kkt; from kkt import *
def mono(t,P):
    """monomial prod x^e with x>=0: dict var->exponent, or None"""
    o=t[0]
    if o=='v': return {t[1]:1.} if P.lb[t[1]]>=0 else None
    if o=='^' and t[2][0]=='n': a=mono(t[1],P); return None if a is None else {j:e*float(t[2][1]) for j,e in a.items()}
    if o=='*':
        r={}
        for b in t[1:]:
            a=mono(b,P)
            if a is None: return None
            for j,e in a.items(): r[j]=r.get(j,0)+e
        return r
    return None
def const(t): return float(t[1]) if t[0]=='n' else -const(t[1]) if t[0]=='neg' and const(t[1]) is not None else None
def curv(t,P):
    """set of proven curvatures {'cvx','ccv'} on the box (variables used in powers/logs must have lb>=0)"""
    o=t[0]; B={'cvx','ccv'}; flip=lambda S:{'cvx' if c=='ccv' else 'ccv' for c in S}
    if o in 'nv': return B
    if o=='+': r=B
    if o=='+':
        for b in t[1:]: r=r&curv(b,P)
        return r
    if o=='-': return curv(t[1],P)&flip(curv(t[2],P))
    if o=='neg': return flip(curv(t[1],P))
    if o=='*':
        cs=[const(b) for b in t[1:]]; c=1.; rest=[]
        for b,k in zip(t[1:],cs):
            if k is None: rest.append(b)
            else: c*=k
        if not rest: return B
        # flatten constants hidden in nested products
        fl=[]
        def go(b):
            nonlocal c
            if b[0]=='*': [go(d) for d in b[1:]]
            elif const(b) is not None: c*=const(b)
            else: fl.append(b)
        [go(b) for b in rest]; 
        if len(fl)==1: r=curv(fl[0],P)
        elif len(fl)==2 and fl[0]==fl[1] and fl[0][0]=='v': r={'cvx'}
        else:
            m=mono(('*',*fl),P); r=set()
            if m is not None:
                if all(e<=0 for e in m.values()): r={'cvx'}
                elif all(e>=0 for e in m.values()) and sum(m.values())<=1+1e-15: r={'ccv'}
        return r if c>0 else flip(r) if c<0 else B
    if o=='log': return {'ccv'} if 'ccv' in curv(t[1],P) else set()
    if o=='exp': return {'cvx'} if 'cvx' in curv(t[1],P) else set()
    if o=='^' and t[2][0]=='n' or o=='^' and const(t[2]) is not None:
        p=const(t[2]); m=mono(t,P)
        if m is not None and len(m)==1: e=next(iter(m.values())); return {'ccv'} if 0<e<=1 else {'cvx'}
        inner=curv(t[1],P)
        if len(inner)==2:            # affine base (must stay nonnegative on the domain where the model is defined)
            return {'ccv'} if 0<p<=1 else {'cvx'} if p<0 or p==2 else set()
        if 0<p<=1 and 'ccv' in inner: return {'ccv'}
        if p<0 and t[1][0]=='+':   # (sum c_i m_i)^p, p=-1/rho: m_i=q_i^-rho with q_i monomials of exponents >=0 and degree <=1 (concave); the CES function (sum c_i q_i^-rho)^(-1/rho), rho>0, is concave and nondecreasing
            for b in t[1][1:]:
                c=1.; q=[]
                def go2(d):
                    nonlocal c
                    if d[0]=='*': [go2(e) for e in d[1:]]
                    elif const(d) is not None: c*=const(d)
                    else: q.append(d)
                go2(b); m=mono(('*',*q),P) if q else None
                if m is None or c<=0 or not(all(e<=0 for e in m.values()) and -p*-sum(m.values())<=1+1e-12): return set()
            return {'ccv'}
        return set()
    if o=='/' and const(t[2]) is not None: r=curv(t[1],P); return r if const(t[2])>0 else flip(r)
    return set()
def cert(nm,verbose=True):
    P=read(nm); xs=[solx(P,z) for z in readsol(nm).values()]; sg=1 if P.sense=='min' else -1; X=min(xs,key=lambda x:sg*objective(P,x)); x,l,lx,f,st=solve(P,X); bad=[]; nl=0
    fo=curv(P.obj,P) if P.obj else {'cvx','ccv'}
    if ('cvx' if sg>0 else 'ccv') not in fo: bad.append('obj')
    for k in range(P.m):
        if P.con[k] and P.con[k][0]!='n':
            nl+=1; c=curv(P.con[k],P)
            if len(c)<2 and ('cvx' if l[k]>0 else 'ccv') not in c: bad.append(k)
    if bad: 
        # tiny multipliers of the wrong sign can simply be set to zero
        for k in list(bad):
            if k!='obj' and abs(l[k])<1e-6*max(1,abs(f)): l[k]=0.; bad.remove(k)
    if verbose: print(nm,st,'value %.10g listed %.10g'%(f,objective(P,X)),'nonlinear rows',nl,'rows not convex in the Lagrangian',len(bad),bad[:5])
    return P,X,x,l,f,sg,bad
if __name__=='__main__':
    for nm in sys.argv[1:]:
        globals().pop('CO',None)
        t0=time.time(); P,X,x,l,f,sg,bad=cert(nm)
        if bad: continue
        l=l.copy()
        for j in range(P.n):          # a variable with an infinite bound whose rows all have negligible multipliers: make them exactly zero, so its slope is exactly zero
            if P.ub[j]>1e19 or P.lb[j]<-1e19:
                ks=[k for k in CO[j]] if 'CO' in globals() else None
                if ks is None: CO=collections.defaultdict(list); [CO[i].append(k) for k in range(P.m) for i in rowvars(P,k)]; globals()['CO']=CO; ks=CO[j]
                if ks and max(abs(l[k]) for k in ks)<1e-8:
                    for k in ks: l[k]=0.
        for k in range(P.m):         # inequality multipliers must have the sign of an existing side
            if l[k]>0 and P.cu[k]>1e19: l[k]=0.
            if l[k]<0 and P.cl[k]<-1e19: l[k]=0.
        side=np.array([P.cl[k] if P.cl[k]==P.cu[k] else (P.cu[k] if l[k]>0 else P.cl[k] if l[k]<0 else 0.) for k in range(P.m)],float)
        z,ff,g,cv=build(P); La=sg*ff+ca.dot(ca.DM(l),ca.vertcat(*g)-ca.DM(side)); F=ca.Function('F',[z],[La,ca.gradient(La,z)]); y=np.clip(x,P.lb,P.ub); v,d=F(y); v=float(v); d=np.array(d).ravel(); lb=np.array(P.lb,float); ub=np.array(P.ub,float); tot=v; inf=[]
        for j in range(P.n):
            if d[j]>0: 
                if lb[j]>-1e19: tot+=d[j]*(lb[j]-y[j])
                elif d[j]: inf.append(j)
            elif d[j]<0:
                if ub[j]<1e19: tot+=d[j]*(ub[j]-y[j])
                else: inf.append(j)
        print('  Lagrangian value',sg*v,'after finite bounds',sg*tot,'directions without a bound',len(inf),'largest slope there %.2e'%max([abs(d[j]) for j in inf],default=0),'%.0fs'%(time.time()-t0)); np.savez('runs/kktcert_%s.npz'%nm,y=y,l=l,d=d,tot=tot,inf=np.array(inf,int))
