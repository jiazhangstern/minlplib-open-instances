"""best flows for a fixed on/off design of the true model: nonlinear program (Ipopt) in flows, contents and qualities.  python work/nlpfix.py NN FILES...  [late: add the best deliveries after the last supply first]"""
import sys; sys.path[:0]=['work','.']
from lns_hi import *
import casadi as ca
def nlp(cm,f0,z,starts=1,seed=0,mg=1e-7,tl=20.):
    D,P,T=cm.D,cm.P,cm.T; on=[i for i in range(len(z)) if z[i]]; Q=quals(cm); IN={};OUT={}; f0=np.asarray(f0,float)
    for i in on: a=cm.arcs[i]; IN.setdefault((a[2],a[3]),[]).append(i); OUT.setdefault((a[1],a[3]),[]).append(i)
    X=[];lx=[];ux=[];x0=[];G=[];lg=[];ug=[]
    def var(l,u,v): s=ca.SX.sym('x%d'%len(X)); X.append(s); lx.append(l); ux.append(u); x0.append(min(max(v,l),u)); return s
    F={i:var(cm.arcs[i][5],cm.arcs[i][6],f0[i]) for i in on}; x_,A,g=cm.recover(f0,z); I={}; q={}
    for b in cm.B:
        for t in range(T):
            In=IN.get((b,t),[]); Out=OUT.get((b,t),[])
            if not In and not Out: I[b,t]=I.get((b,t-1),0.); [q.__setitem__((k,b,t),q.get((k,b,t-1),None)) for k in range(len(Q))]; continue
            I[b,t]=var(0.,cm.cap[b,t],A[b,t].sum()); G.append(I[b,t]-I.get((b,t-1),0.)-sum(F[i] for i in In)+sum(F[i] for i in Out)); lg.append(0.); ug.append(0.)
            for k,(qs,U) in enumerate(Q):
                if not In: q[k,b,t]=q[k,b,t-1]; continue
                lo,hi=min(qs),max(qs); v0=float(np.dot(qs,A[b,t])/A[b,t].sum()) if A[b,t].sum()>1e-6 else hi; q[k,b,t]=var(lo,hi,v0)
                e=q[k,b,t]*I[b,t]-(q.get((k,b,t-1)) if q.get((k,b,t-1)) is not None else 0.)*I.get((b,t-1),0.)
                for i in In: a=cm.arcs[i]; e-=F[i]*(qs[cm.S.index(a[1])] if a[1] in cm.S else q[k,a[1],t-1])
                G.append(e); lg.append(0.); ug.append(ca.inf)        # q is at least the true quality
    for i in on:
        a=cm.arcs[i]
        if a[2] in cm.Dn:
            for k,(qs,U) in enumerate(Q):
                u=U[cm.Dn.index(a[2])]
                if u<max(qs): G.append(q[k,a[1],a[3]-1]); lg.append(-ca.inf); ug.append(u-mg)
    for s in cm.S:
        for t in range(T):
            if D.sup[s,t]>0:
                if not OUT.get((s,t)): return None
                G.append(sum(F[i] for i in OUT[s,t])); lg.append(D.sup[s,t]); ug.append(D.sup[s,t])
    for d in cm.Dn:
        for t in range(T):
            j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; L=IN.get((d,t),[])
            if L: G.append(sum(F[i] for i in L)); lg.append(P.lb[j]); ug.append(P.ub[j])
            elif P.lb[j]>0: return None
    obj=-sum(cm.c[i]*F[i] for i in on); S=ca.nlpsol('s','ipopt',dict(x=ca.vertcat(*X),f=obj,g=ca.vertcat(*G)),{'print_time':0,'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.tol':1e-9,'ipopt.max_iter':600,'ipopt.max_wall_time':tl,'ipopt.bound_relax_factor':0.}); best=None; rng=np.random.default_rng(seed); x0=np.array(x0); lx=np.array(lx); ux=np.array(ux)
    for r in range(starts):
        w=x0 if r==0 else np.clip(x0*(1+.3*rng.standard_normal(len(x0))),lx,ux); s=S(x0=w,lbx=lx,ubx=ux,lbg=lg,ubg=ug); st=S.stats()['return_status']
        if not S.stats()['success'] and st not in('Solved_To_Acceptable_Level',): continue
        x=np.array(s['x']).ravel(); f=np.zeros(len(z)); 
        for k,i in enumerate(on): f[i]=x[k]
        v=value(cm,f,z)
        if best is None or v>best[0]: best=(v,f)
    return best
def topoint(cm,f,z,starts=1,seed=0):
    r=nlp(cm,f,z,starts,seed)
    if r is None: return None
    return polish(cm,r[1],z) or ('raw',r[0])
def addlate(cm,f,z,rho=200.,tl=20.,free_=False):
    """best deliveries after the last supply period for given early transfers; quality above the limits allowed at the price rho"""
    Q=qualm(cm); Ts=max(t for s in cm.S for t in range(cm.T) if cm.D.sup[s,t]>0); late={i for i,a in enumerate(cm.arcs) if a[3]>Ts}; C=levels(cm,f,z,Q); al=[]
    for (qs,U),v,K in zip(Q,quality(cm,f,z,Q),C):
        A={}
        for b in cm.B:
            L=[w for w,_ in K[b]]
            for t in range(cm.T): A[b,t]=set(range(len(L))) if t<Ts else {min(range(len(L)),key=lambda k:abs(L[k]-snap(v[b,Ts],U,max(qs))))} if (b,Ts) in v else {len(L)-1}
        al.append(A)
    return solve(cm,Q,C,z,late,-1e6,tl,1,allow=None if free_ else al,pen=rho)
if __name__=='__main__':
    n=sys.argv[1]; cm=CM('mpbp_'+n); best=float(open('work/sol/mpbp_%s.sol'%n).readline().split()[1])
    for fn in [q for q in sys.argv[2:] if q!='late']:
        q=np.load(fn); f=q['f']; z=[int(v>.5) for v in q['z']]
        if 'late' in sys.argv: st,v,f,z=addlate(cm,f,z)
        if f is None: print(fn,'no late part'); continue
        t0=time.time(); p=topoint(cm,f,z,2); print(fn,'relaxed %.3f'%value(cm,f,z),'true',p and p[:2],'%.1fs'%(time.time()-t0),'stored %.4f'%best,flush=True)
        if p and p[0]!='raw' and p[0]>best: x=p[2]; best=finish(cm,np.array([x[a[0]] for a in cm.arcs]),z,None,best,'nlp')
