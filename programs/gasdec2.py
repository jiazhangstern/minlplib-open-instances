"""gasprod_sarawak*: first stage = 38 binaries y, scenarios independent given y.  Master MILP: min c'y + sum th_s; cuts th_s >= v - pi'y with v <= min over (x_s,y) of f_s(x_s)+pi'y (SCIP dual bound), valid for every y.
pi from the scenario NLP at the current y; when that is not tight, integer cut th_s >= V_s(yk) - (V_s(yk)-L_s)*dist(y,yk)."""
import sys,time; from wno import *; import pyscipopt as ps,multiprocessing as mp,numpy as np,highspy
class G:
    def __init__(s,nm):
        P=s.P=read(nm); s.nm=nm; R=s.R=[rowvars(P,k) for k in range(P.m)]; s.Z=sorted(P.int); Z=set(s.Z); g=nx.Graph(); g.add_nodes_from(j for j in range(P.n) if j not in Z)
        for v in R: v=[j for j in v if j not in Z]; [g.add_edge(v[0],b) for b in v[1:]]
        s.sc=[sorted(c) for c in sorted(nx.connected_components(g),key=min)]; lab={j:i for i,c in enumerate(s.sc) for j in c}; s.S=len(s.sc); s.rows=[[] for _ in s.sc]; s.yr=[]
        for k in range(P.m):
            l={lab[j] for j in R[k] if j in lab}; assert len(l)<=1
            if l: s.rows[l.pop()].append(k)
            else: s.yr.append(k)
        s.og={j:float(c) for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}; assert P.sense=='min' and (not P.obj or P.obj[0]=='n'); s.X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x))); s.UB=objective(P,s.X); s.c0=float(P.obj[1]) if P.obj else 0.
    def solve(s,i,pi,fix,TL,gap):
        P=s.P; m=ps.Model(); m.hideOutput(); v={}
        for j in s.sc[i]: l,u=P.lb[j],P.ub[j]; v[j]=m.addVar(P.vn[j],lb=None if l<-1e19 else l,ub=None if u>1e19 else u)
        for n,j in enumerate(s.Z): v[j]=m.addVar(P.vn[j],vtype='B') if fix is None else m.addVar(P.vn[j],lb=fix[n],ub=fix[n])
        def ex(e):
            o=e[0]
            if o=='n': return float(e[1])
            if o=='v': return v[e[1]]
            a=[ex(b) for b in e[1:]]; return ps.quicksum(a) if o=='+' else a[0]-a[1] if o=='-' else -a[0] if o=='neg' else a[0]*a[1] if o=='*' else a[0]**float(e[2][1]) if o=='^' else 1/0
        for k in s.rows[i]+(s.yr if fix is None else []):
            x=ps.quicksum(float(c)*v[j] for j,c in P.J[k].items() if c)
            if P.con[k]: x=x+ex(P.con[k])
            if P.cl[k]==P.cu[k]: m.addCons(x==P.cl[k])
            else:
                if P.cl[k]>-1e19: m.addCons(x>=P.cl[k])
                if P.cu[k]<1e19: m.addCons(x<=P.cu[k])
        ob=ps.quicksum(s.og.get(j,0.)*v[j] for j in s.sc[i])
        if fix is None: ob=ob+ps.quicksum(float(p)*v[j] for p,j in zip(pi,s.Z) if p)
        m.setObjective(ob,'minimize'); m.setParam('limits/time',TL); m.setParam('limits/gap',gap); m.setParam('limits/absgap',.01); m.setParam('numerics/feastol',1e-7); m.optimize(); st=m.getStatus()
        if st=='infeasible': return np.inf,None,None,st
        S=m.getBestSol() if m.getNSols() else None; return m.getDualbound(),(m.getPrimalbound() if S else None),({j:m.getSolVal(S,w) for j,w in v.items()} if S else None),st
def slope(i,yk,x):
    """d V_i / d y at y=yk from a local NLP on the scenario (Ipopt duals of the fixed y)"""
    import casadi as ca; P=G_.P; idx=G_.sc[i]+G_.Z; pos={j:n for n,j in enumerate(idx)}; z=ca.SX.sym('z',len(idx))
    def cv(e):
        o=e[0]
        if o=='n': return float(e[1])
        if o=='v': return z[pos[e[1]]]
        a=[cv(b) for b in e[1:]]; return sum(a) if o=='+' else a[0]-a[1] if o=='-' else -a[0] if o=='neg' else a[0]*a[1] if o=='*' else a[0]**float(e[2][1])
    g=[sum(float(c)*z[pos[j]] for j,c in P.J[k].items() if c)+(cv(P.con[k]) if P.con[k] else 0) for k in G_.rows[i]]; f=sum(G_.og.get(j,0.)*z[pos[j]] for j in G_.sc[i]); S=ca.nlpsol('S','ipopt',dict(x=z,f=f,g=ca.vertcat(*g)),{'print_time':0,'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.max_iter':400,'ipopt.fixed_variable_treatment':'make_constraint'})
    n=len(G_.sc[i]); l=[P.lb[j] for j in G_.sc[i]]+list(yk); u=[P.ub[j] for j in G_.sc[i]]+list(yk); r=S(x0=[x[j] for j in G_.sc[i]]+list(yk),lbx=l,ubx=u,lbg=[P.cl[k] for k in G_.rows[i]],ubg=[P.cu[k] for k in G_.rows[i]]); return np.array(r['lam_x']).ravel()[n:]      # dV/dy = -lam_x
def job(a):
    i,yk,TL=a; t0=time.time(); lb,ub,x,st=G_.solve(i,None,yk,TL,1e-6)
    if x is None: return i,lb,ub,None,None,st,time.time()-t0
    try: pi=slope(i,yk,x)
    except Exception: pi=np.zeros(len(yk))
    pi=np.where(np.isfinite(pi),pi,0.); v,vu,x2,st2=G_.solve(i,pi,None,TL,1e-6); return i,lb,ub,pi,v,st+'/'+st2,time.time()-t0
def init(nm): global G_; G_=G(nm)
if __name__=='__main__':
    nm=sys.argv[1]; NW=int(sys.argv[2]); TT=float(sys.argv[3]); G_=g=G(nm); t0=time.time(); ny=len(g.Z); c=np.array([g.og.get(j,0.) for j in g.Z]); print(nm,'scenarios',g.S,'UB',g.UB,flush=True); pool=mp.get_context('fork').Pool(NW,init,(nm,)); cuts=[]; UB=g.UB; ybest=None; Lmin=None; LB=-np.inf; seen={}
    yk=np.round(g.X[g.Z]); it=0
    def relaxes(k,j): cc=float(g.P.J[k][j]); return g.P.cl[k]!=g.P.cu[k] and (cc<0 if g.P.cu[k]<1e19 else cc>0) and not(g.P.cu[k]<1e19 and g.P.cl[k]>-1e19)
    def innl(t,j): return t==('v',j) or any(isinstance(b,tuple) and innl(b,j) for b in t[1:])
    mono=all(relaxes(k,j) and not(g.P.con[k] and innl(g.P.con[k],j)) for i in range(g.S) for k in g.rows[i] for j in g.R[k]&set(g.Z)); print('opening a facility only relaxes scenario rows:',mono)
    while time.time()-t0<TT:
        it+=1; key=tuple(int(a) for a in yk); R_=pool.map(job,[(i,yk,60) for i in range(g.S)],chunksize=1); V=sum(r[1] for r in R_); Vu=sum(r[2] for r in R_) if all(r[2] is not None for r in R_) else np.inf; tight=0
        for i,lb,ub,pi,v,st,sec in R_:
            if pi is not None: cuts.append((i,v,pi)); tight+=max(0,lb-(v-pi@yk))
        if it==1: Lmin=[r for r in pool.starmap(G.solve,[(g,i,np.zeros(ny),None,60,1e-4) for i in range(g.S)])]; Lmin=np.array([r[0] for r in Lmin]); print('  free-design floor',Lmin.sum()+c@yk*0,flush=True)
        seen[key]=np.array([r[1] for r in R_]); val=c@yk+Vu+g.c0
        if val<UB-1e-6: UB=val; ybest=key; print('   better design',UB,''.join(map(str,key)),flush=True)
        h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('mip_rel_gap',1e-7); inf=highspy.kHighsInf
        for n in range(ny): h.addVar(0,1); h.changeColIntegrality(n,highspy.HighsVarType.kInteger); h.changeColCost(n,c[n])
        for i in range(g.S): h.addVar(Lmin[i],inf); h.changeColCost(ny+i,1.)
        zi={j:n for n,j in enumerate(g.Z)}
        for k in g.yr: r=[(zi[j],float(a)) for j,a in g.P.J[k].items() if a]; h.addRow(max(g.P.cl[k],-inf),min(g.P.cu[k],inf),len(r),np.array([a for a,_ in r],dtype=np.int32),np.array([b for _,b in r]))
        for i,v,pi in cuts: h.addRow(v-1e-6,inf,ny+1,np.r_[np.arange(ny),ny+i].astype(np.int32),np.r_[pi,1.])
        for ky,vv in seen.items():
            q=np.array(ky)
            for i in range(g.S):
                M=max(vv[i]-Lmin[i],0) if np.isfinite(vv[i]) else 1e5; h.addRow((vv[i] if np.isfinite(vv[i]) else Lmin[i]+1e5)-1e-6-(0 if mono else M*q.sum()),inf,ny+1,np.r_[np.arange(ny),ny+i].astype(np.int32),np.r_[np.where(q==1,0. if mono else -M,M),1.])      # th >= V - M*dist
        h.run(); LB=max(LB,h.getInfo().mip_dual_bound+g.c0); yn=np.round(np.array(h.getSolution().col_value)[:ny]); print('  it',it,'design value %.3f'%val,'cut slack at it %.2f'%tight,'| LB %.3f UB %.3f gap %.2e'%(LB,UB,(UB-LB)/abs(UB)),'slowest %.0fs'%max(r[6] for r in R_),{r[5] for r in R_} if it==1 else '','%.0fs'%(time.time()-t0),flush=True)
        if (UB-LB)/abs(UB)<9e-5: print('CLOSED'); break
        if tuple(int(a) for a in yn) in seen: print('design repeats: scenario tolerance limits the bound'); break
        yk=yn
    print('FINAL',nm,'bound',LB,'UB',UB,'%.0fs'%(time.time()-t0))
