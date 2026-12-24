"""waterno2_T: Lagrangian decomposition over periods.  Prices on tank-level links (3 per boundary) and on the total-inflow row; every period is solved by SCIP and its DUAL bound is used."""
import sys,time,math; from wno import *; import pyscipopt as ps, multiprocessing as mp
class Dec:
    def __init__(s,nm):
        P=s.P=read(nm); s.nm=nm; R,eq,cs,big=split(P); s.R=R; lab={j:i for i,c in enumerate(cs) for j in c}; T=[i for i,c in enumerate(cs) if len(c)>50]; s.big=[sorted(cs[i]) for i in T]; pos={i:t for t,i in enumerate(T)}; s.T=len(T); s.link=[]; small={}
        inner=[[] for _ in T]; s.sumv=[None]*s.T
        for k in eq:
            a,b=sorted(R[k]); la,lb_=lab[a],lab[b]
            if la==lb_ and la in pos: inner[pos[la]].append(k)
            elif la in pos and lb_ in pos: assert abs(pos[la]-pos[lb_])==1; (a,b)=(a,b) if pos[la]<pos[lb_] else (b,a); s.link.append((min(pos[la],pos[lb_]),a,b))      # level at end of t = level at start of t+1
            else: big_,sm=(a,b) if la in pos else (b,a); small[sm]=big_; s.sumv[pos[lab[big_]]]=big_
        E=set(eq); s.rows=[list(i) for i in inner]; s.glob=[]
        for k in range(P.m):
            if k in E: continue
            l=lab[min(R[k])]
            if l in pos: s.rows[pos[l]].append(k)
            else: s.glob.append(k)
        assert len(s.glob)==1; k=s.glob[0]; assert all(float(c)==1 for c in P.J[k].values() if c) and P.cu[k]>1e19 and set(small)==R[k]; s.need=P.cl[k]; s.link.sort(); s.og=P.g if isinstance(P.g,dict) else {j:c for j,c in enumerate(P.g) if c}; s.Z=set(P.int); s.nl=len(s.link); s.small=small
        s.X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x))); s.UB=objective(P,s.X)
    def model(s,t):
        P=s.P; m=ps.Model(); m.hideOutput(); v={}
        for j in s.big[t]: l,u=P.lb[j],P.ub[j]; v[j]=m.addVar(P.vn[j],vtype='B' if j in s.Z else 'C',lb=None if l<-1e19 else l,ub=None if u>1e19 else u)
        def ex(e):
            o=e[0]
            if o=='n': return float(e[1])
            if o=='v': return v[e[1]] if e[1]<P.n else ex(P.ce[e[1]-P.n])
            a=[ex(b) for b in e[1:]]
            if o=='+': return ps.quicksum(a)
            if o=='-': return a[0]-a[1]
            if o=='neg': return -a[0]
            if o=='*': return a[0]*a[1]
            if o=='/': return a[0]/a[1]
            if o=='^': return a[0]**float(e[2][1])
            return getattr(ps,o)(a[0])
        for k in s.rows[t]:
            x=ps.quicksum(float(c)*v[j] for j,c in P.J[k].items() if c)
            if P.con[k] and P.con[k][0]!='n': x=x+ex(P.con[k])
            elif P.con[k]: x=x+float(P.con[k][1])
            l,u=P.cl[k],P.cu[k]
            if l==u: m.addCons(x==l)
            else:
                if u<1e19: m.addCons(x<=u)
                if l>-1e19: m.addCons(x>=l)
        return m,v
    def coef(s,t,lam,mu):        # cost + sum lam_l (end_t - start_{t+1}) + mu (need - sum inflow)
        co={j:float(s.og.get(j,0)) for j in s.big[t]}
        for (tt,a,b),l in zip(s.link,lam):
            if tt==t: co[a]=co.get(a,0)+l
            if tt+1==t: co[b]=co.get(b,0)-l
        co[s.sumv[t]]=co.get(s.sumv[t],0)-mu; return {j:c for j,c in co.items() if c}
def sub(a):
    t,co,TL,gap=a; m,v=D_.model(t); m.setObjective(ps.quicksum(c*v[j] for j,c in co.items()),'minimize'); m.setParam('limits/time',TL); m.setParam('limits/gap',gap); m.setParam('limits/absgap',1e-3); m.setParam('numerics/feastol',1e-7); t0=time.time(); m.optimize(); st=m.getStatus()
    if st=='infeasible': return t,np.inf,None,st,time.time()-t0
    x=None
    if m.getNSols(): S=m.getBestSol(); x={j:m.getSolVal(S,w) for j,w in v.items()}
    return t,m.getDualbound(),x,st,time.time()-t0
def init(nm): global D_; D_=Dec(nm)
if __name__=='__main__':
    nm=sys.argv[1]; NW=int(sys.argv[2]); TLs=float(sys.argv[3]); D_=Dec(nm); print(nm,'periods',D_.T,'links',D_.nl,'need',D_.need,'UB',D_.UB,flush=True)
    from ipo import Loc; S=Loc(D_.P,cpu=20); r=S.S(x0=D_.X,lbx=[D_.X[j] if j in D_.Z else D_.P.lb[j] for j in range(D_.P.n)],ubx=[D_.X[j] if j in D_.Z else D_.P.ub[j] for j in range(D_.P.n)],lbg=D_.P.cl,ubg=D_.P.cu); lg=np.array(r['lam_g']).ravel(); kk={tuple(sorted(D_.R[k])):k for k in range(D_.P.m) if len(D_.R[k])==2}
    lam=np.array([lg[kk[tuple(sorted((a,b)))]]*float(D_.P.J[kk[tuple(sorted((a,b)))]][a]) for _,a,b in D_.link]); mu=max(0.,-lg[D_.glob[0]]); print('start prices',np.round(lam,2),'mu',round(mu,3),'NLP value',float(r['f']))
    pool=mp.get_context('fork').Pool(NW,init,(nm,)); t0=time.time(); TT=float(sys.argv[4]); import json; from cvxopt import matrix,solvers; solvers.options['show_progress']=False
    # cuts per period: value = base + g.y for y=(lam,mu); base = cost of the feasible period point, g its price gradient
    nY=D_.nl+1; cuts=[[] for _ in range(D_.T)]
    def grad(t,x):
        g=np.zeros(nY)
        for i,(tt,a,b) in enumerate(D_.link):
            if tt==t: g[i]+=x[a]
            if tt+1==t: g[i]-=x[b]
        g[-1]=-x[D_.sumv[t]]; return sum(float(D_.og.get(j,0))*x[j] for j in x),g
    for t in range(D_.T): cuts[t].append(grad(t,{j:D_.X[j] for j in D_.big[t]}))
    def ev(y):
        tot=y[-1]*D_.need; bs=np.zeros(D_.T); mx=0
        for t,b,x,st,sec in pool.imap_unordered(sub,[(t,D_.coef(t,y[:-1],y[-1]),TLs,2e-5) for t in range(D_.T)]):
            bs[t]=b; tot+=b; mx=max(mx,sec)
            if x is not None: cuts[t].append(grad(t,x))
        return tot,bs,mx
    y=np.r_[lam,mu]; fn='runs/wnolag_%s.npz'%nm; import os
    if os.path.exists(fn): y=np.load(fn)['y']
    best,bs,mx=ev(y); yb=y.copy(); w=1.; it=0; sc=np.r_[np.full(D_.nl,1.),4.]; print('start bound',best,'slowest period %.1fs'%mx,flush=True); np.savez(fn,y=yb,b=best,bs=bs)
    while time.time()-t0<TT:
        # proximal bundle master: max mu*need + sum theta_t - (1/2w) |(y-yb)/sc|^2
        nv=nY+D_.T; Q=np.zeros((nv,nv)); Q[range(nY),range(nY)]=1/(w*sc**2); q=np.zeros(nv); q[:nY]=-yb/(w*sc**2); q[nY-1]-=D_.need; q[nY:]=-1; G=[];h=[]
        for t in range(D_.T):
            for a,g in cuts[t]: r=np.zeros(nv); r[:nY]=-g; r[nY+t]=1; G.append(r); h.append(a)
        r=np.zeros(nv); r[nY-1]=-1; G.append(r); h.append(0.); z=np.array(solvers.qp(matrix(Q),matrix(q),matrix(np.array(G)),matrix(np.array(h)))['x']).ravel(); yn=z[:nY]; yn[-1]=max(yn[-1],0); mod=yn[-1]*D_.need+z[nY:].sum(); it+=1
        if mod-best<2e-5*D_.UB: print('prices optimal: model value',mod); break
        v,b2,mx=ev(yn); ok=v>=best+.1*(mod-best)
        if v>best: best=v; yb=yn.copy(); bs=b2; np.savez(fn,y=yb,b=best,bs=bs)
        w=w*2 if ok else max(w*.5,1e-2); print('  it',it,'value %.4f best %.4f model %.4f'%(v,best,mod),'step',round(w,3),'slowest %.1fs'%mx,'%.0fs'%(time.time()-t0),flush=True)
    print('FINAL',nm,'bound',best,'UB',D_.UB,'%.0fs'%(time.time()-t0))
