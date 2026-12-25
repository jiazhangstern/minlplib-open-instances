"""mpbp_*: commodity model.  python mps.py NAME SECONDS SEED [opts]"""
from mpm import *; import json, time, casadi as ca
from pyscipopt import Model, quicksum, Eventhdlr, SCIP_EVENTTYPE
class CM:
    """compact data"""
    def __init__(s,nm):
        D=data(nm); s.D=D; P=D.P; s.P=P; s.T=D.T; s.nS=len(D.S); s.B=D.B; s.Dn=D.D; s.S=D.S
        q=[]; s.qd={}
        for k in range(D.nq):
            key=(tuple(D.qs[k]),tuple(D.lim[d,k,'u'] for d in D.D),tuple(D.lim[d,k,'l'] for d in D.D))
            if key not in q: q.append(key)
        s.q=q; s.arcs=D.arcs; s.g=P.g
        # demand composition cuts: sum_s (q_s-U) g_s <= 0
        s.cuts={d:[] for d in D.D}
        for qs,U,L in q:
            for i,d in enumerate(D.D):
                r=[a-U[i] for a in qs]; 
                if max(r)>1e-12: s.cuts[d].append(r)
                r=[L[i]-a for a in qs]
                if max(r)>1e-12: s.cuts[d].append(r)
        s.inA={}; s.outA={}
        for i,a in enumerate(s.arcs): s.inA.setdefault((a[2],a[3]),[]).append(i); s.outA.setdefault((a[1],a[3]),[]).append(i)
        s.cap={(b,t):P.ub[D.inv[b,t]] for b in D.B for t in range(D.T)}
        def ubd(a):
            u=a[6]
            if a[1] in D.S: u=min(u,D.sup[a[1],a[3]])
            if a[1] in D.B and a[3]>0: u=min(u,s.cap[a[1],a[3]-1])
            if a[2] in D.B: u=min(u,s.cap[a[2],a[3]])
            return u
        s.arcs=[a[:6]+(ubd(a),) for a in s.arcs]
        s.c=[P.g.get(a[0],0.)+0. for a in s.arcs]; s.cb=[P.g.get(a[4],0.) for a in s.arcs]
        s.const={}
        used={a[0] for a in s.arcs}|{a[4] for a in s.arcs}; s.other={j:c for j,c in P.g.items() if c and j not in used}
        assert P.obj is None or P.obj[0]=='n' and float(P.obj[1])==0
        assert P.sense=='max' and all((k in D.invvar or any(k in v for v in D.ext.values())) for k in s.other),s.other
    def recover(s,f,z):
        """f: arc flows (array).  exact forward simulation of compositions, full original point"""
        D=s.D; P=s.P; x=[0.]*P.n; A={(b,-1):np.zeros(s.nS) for b in s.B}; I={(b,-1):0. for b in s.B}
        for i,a in enumerate(s.arcs): x[a[0]]=f[i]; x[a[4]]=float(z[i])
        g=np.zeros((len(s.arcs),s.nS)); pc={}
        for t in range(s.T):
            for b in s.B:
                tot=A[b,t-1].sum()
                for i in s.outA.get((b,t),[]): g[i]=A[b,t-1]*(f[i]/tot) if f[i]>0 else 0.
            for si,sn in enumerate(s.S):
                for i in s.outA.get((sn,t),[]): g[i]=0; g[i,si]=f[i]
            for b in s.B:
                out=sum((f[i] for i in s.outA.get((b,t),[])),0.); inn=sum((g[i] for i in s.inA.get((b,t),[])),np.zeros(s.nS))
                r=A[b,t-1]; tot=r.sum()
                rem=r*(1-out/tot) if out>0 else r
                if tot-out<1e-10 and out>0: rem=np.zeros(s.nS)
                A[b,t]=rem+inn; x[D.inv[b,t]]=A[b,t].sum()
        for (q,b,t),c in D.Cvar.items():
            tot=A[b,t].sum(); x[c]=float(D.qs[q]@A[b,t]/tot) if tot>1e-12 else 0.
        for d in s.Dn:
            for t in range(s.T):
                rec=sum(f[i] for i in s.inA.get((d,t),[]))
                js=[j for j in D.ext.get((d,t),[])]; 
                fr=[j for j in js if P.ub[j]>0]; assert len(fr)==1; x[fr[0]]=rec
        return x,A,g
def build(cm,seed=0,relax=False,share=True,cutm=0.):
    m=Model(); P=cm.P; D=cm.D; T=cm.T; nS=cm.nS; n=len(cm.arcs)
    f=[m.addVar(lb=0,ub=a[6],name='f%d'%i) for i,a in enumerate(cm.arcs)]; z=[m.addVar(vtype='B',name='z%d'%i) for i in range(n)]
    g=[[m.addVar(lb=0,ub=a[6],name='g%d_%d'%(i,s)) for s in range(nS)] if a[1] in cm.B else None for i,a in enumerate(cm.arcs)]
    y={(b,t):m.addVar(vtype='B',name='y%d_%d'%(b,t)) for b in cm.B for t in range(T)}
    I={(b,t):m.addVar(lb=0,ub=cm.cap[b,t],name='I%d_%d'%(b,t)) for b in cm.B for t in range(T)}
    A={(b,s,t):m.addVar(lb=0,ub=cm.cap[b,t],name='A%d_%d_%d'%(b,s,t)) for b in cm.B for t in range(T) for s in range(nS)}
    p={(b,s,t):m.addVar(lb=0,ub=1,name='p%d_%d_%d'%(b,s,t)) for b in cm.B for t in range(T) for s in range(nS)}
    for i,a in enumerate(cm.arcs):
        m.addCons(f[i]<=a[6]*z[i]); m.addCons(f[i]>=a[5]*z[i])
        if a[1] in cm.B: m.addCons(z[i]<=1-y[a[1],a[3]])
        if a[2] in cm.B: m.addCons(z[i]<=y[a[2],a[3]])
        if a[1] in cm.B:
            m.addCons(quicksum(g[i])==f[i])
            if a[3]==0: m.chgVarUb(f[i],0); m.chgVarUb(z[i],0); continue
            if not relax:
                for s in range(nS): m.addCons(g[i][s]==p[a[1],s,a[3]-1]*f[i])
            if a[2] in cm.Dn:
                for r in cm.cuts[a[2]]:
                    m.addCons(quicksum(r[s]*g[i][s] for s in range(nS))<=0); M=max(r); b,t=a[1],a[3]
                    m.addCons(quicksum(r[s]*A[b,s,t-1] for s in range(nS))<=M*cm.cap[b,t-1]*(1-z[i])-cutm); m.addCons(quicksum(r[s]*p[b,s,t-1] for s in range(nS))<=M*(1-z[i]))
    for s,sn in enumerate(cm.S):
        for t in range(T):
            m.addCons(quicksum(f[i] for i in cm.outA.get((sn,t),[]))==D.sup[sn,t])
            if D.sup[sn,t]>0: m.addCons(quicksum(z[i] for i in cm.outA.get((sn,t),[]))>=1)
    for b in cm.B:
        for t in range(T):
            In=cm.inA.get((b,t),[]); Out=cm.outA.get((b,t),[]); m.addCons(quicksum(A[b,s,t] for s in range(nS))==I[b,t]); m.addCons(quicksum(p[b,s,t] for s in range(nS))==1)
            for s in range(nS):
                e=quicksum(g[i][s] for i in In if g[i] is not None)+quicksum(f[i] for i in In if g[i] is None and cm.arcs[i][1]==cm.S[s])-quicksum(g[i][s] for i in Out)
                m.addCons(A[b,s,t]==(A[b,s,t-1] if t>0 else 0)+e)
                if not relax: m.addCons(A[b,s,t]==p[b,s,t]*I[b,t])
            # strong mode rows
            ub=min(cm.cap[b,t],sum(cm.arcs[i][6] for i in In)); m.addCons(quicksum(f[i] for i in In)<=ub*y[b,t])
            if t>0: m.addCons(quicksum(f[i] for i in Out)<=cm.cap[b,t-1]*(1-y[b,t])); m.addCons(quicksum(f[i] for i in Out)<=I[b,t-1])
            if t>0:   # composition can change only while filling
                for s in range(nS): m.addCons(p[b,s,t]-p[b,s,t-1]<=y[b,t]); m.addCons(p[b,s,t-1]-p[b,s,t]<=y[b,t])
    ex=quicksum(cm.c[i]*f[i]+cm.cb[i]*z[i] for i in range(n) if cm.c[i] or cm.cb[i])
    oth=[]
    for j,c in cm.other.items():
        if j in D.invvar:
            k=D.invvar[j]
            if k in I: oth.append(c*I[k])
            else: assert P.ub[j]==0
    for d in cm.Dn:
        for t in range(T):
            js=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0]; assert len(js)==1; j=js[0]; r=quicksum(f[i] for i in cm.inA.get((d,t),[]))
            m.addCons(r<=P.ub[j]); 
            if P.lb[j]>0: m.addCons(r>=P.lb[j]); m.addCons(quicksum(z[i] for i in cm.inA.get((d,t),[]))>=1)
            if P.g.get(j,0): oth.append(P.g[j]*r)
    m.setObjective(ex+quicksum(oth),'maximize'); m.setParam('randomization/randomseedshift',seed); m.data=dict(f=f,z=z,g=g,y=y,I=I,A=A,p=p); return m
def warm(cm,m,x):
    """add the original point x as a start solution"""
    n=len(cm.arcs); f=np.array([x[a[0]] for a in cm.arcs]); z=[round(x[a[4]]) for a in cm.arcs]; _,A,g=cm.recover(f,z); d=m.data; s=m.createSol(); S=lambda v,a:m.setSolVal(s,v,float(a))
    for i in range(n):
        S(d['f'][i],f[i]); S(d['z'][i],z[i])
        if d['g'][i] is not None: [S(d['g'][i][k],g[i,k]) for k in range(cm.nS)]
    for b in cm.B:
        pr=np.r_[1.,np.zeros(cm.nS-1)]
        # composition of the next fill for initially empty tanks
        for t in range(cm.T):
            I=A[b,t].sum(); S(d['I'][b,t],I); fill=any(z[i] for i in cm.inA.get((b,t),[])); S(d['y'][b,t],1. if fill else 0.)
            if I>1e-9: pr=A[b,t]/I
            for k in range(cm.nS): S(d['A'][b,k,t],A[b,t][k]); S(d['p'][b,k,t],pr[k])
    return m.addSol(s,free=True)
def polish(cm,f0,z,A0,g0,margin=1e-9):
    """fixed binaries: solve the NLP in flows with commodity variables to high accuracy; return flows"""
    n=len(cm.arcs); act=[i for i in range(n) if z[i]>.5]; pos={i:k for k,i in enumerate(act)}; F=ca.SX.sym('f',len(act)); T=cm.T; D=cm.D; P=cm.P; nS=cm.nS
    G=[]; lg=[]; ug=[]
    def con(e,l,u): G.append(e); lg.append(l); ug.append(u)
    # split-fraction variables would nest; use A as variables
    keys=[(b,t) for b in cm.B for t in range(T)]; kp={k:i for i,k in enumerate(keys)}; Av=ca.SX.sym('A',len(keys)*nS); AA=lambda b,s,t:Av[kp[b,t]*nS+s] if t>=0 else 0
    xi=ca.SX.sym('xi',len(act)); obj=0; x0=[f0[i] for i in act]; a0=[A0[b,t][s] for b,t in keys for s in range(nS)]; r0=[]
    gg={}
    for i in act:
        a=cm.arcs[i]; k=pos[i]
        if a[1] in cm.B:
            b,t=a[1],a[3]; gg[i]=[xi[k]*AA(b,s,t-1) for s in range(nS)]; con(F[k]-sum(gg[i]),0,0); r0.append(f0[i]/max(1e-9,A0[b,t-1].sum()))
            if a[2] in cm.Dn:
                for r in cm.cuts[a[2]]: con(sum(r[s]*gg[i][s] for s in range(nS)),-ca.inf,-margin*(max(r)-min(r)) if False else -margin)
        else: gg[i]=[F[k] if cm.S[s]==a[1] else 0 for s in range(nS)]; r0.append(0.)
        obj+=cm.c[i]*F[k]
    for sn in cm.S:
        for t in range(T):
            L=[F[pos[i]] for i in cm.outA.get((sn,t),[]) if i in pos]
            if L: con(sum(L)-D.sup[sn,t],0,0)
            else: assert D.sup[sn,t]==0
    for b,t in keys:
        In=[i for i in cm.inA.get((b,t),[]) if i in pos]; Out=[i for i in cm.outA.get((b,t),[]) if i in pos]
        for s in range(nS): con(AA(b,s,t)-AA(b,s,t-1)-sum(gg[i][s] for i in In)+sum(gg[i][s] for i in Out),0,0)
        con(sum(AA(b,s,t) for s in range(nS)),-ca.inf,cm.cap[b,t]-margin)
        if Out: con(sum(xi[pos[i]] for i in Out),-ca.inf,1)
    for j,c in cm.other.items():
        if j in D.invvar and D.invvar[j] in kp: b,t=D.invvar[j]; obj+=c*sum(AA(b,s,t) for s in range(nS))
    for d in cm.Dn:
        for t in range(T):
            j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; L=[F[pos[i]] for i in cm.inA.get((d,t),[]) if i in pos]
            if L: con(sum(L),P.lb[j]+(margin if P.lb[j]>0 else 0),P.ub[j]-margin); obj+=P.g.get(j,0)*sum(L)
            else: assert P.lb[j]==0
    S=ca.nlpsol('S','ipopt',{'x':ca.vertcat(F,Av,xi),'f':-obj/1e3,'g':ca.vertcat(*G)},{'ipopt.print_level':0,'print_time':0,'ipopt.sb':'yes','ipopt.tol':1e-10,'ipopt.constr_viol_tol':1e-11,'ipopt.max_iter':500,'ipopt.bound_relax_factor':0.,'ipopt.mu_strategy':'adaptive'})
    lo=[cm.arcs[i][5]+margin for i in act]+[0]*len(a0)+[0]*len(act); up=[cm.arcs[i][6]-margin for i in act]+[ca.inf]*len(a0)+[1]*len(act)
    r=S(x0=x0+a0+r0,lbx=lo,ubx=up,lbg=lg,ubg=ug); v=np.array(r['x']).ravel(); f=np.zeros(n)
    for i in act: f[i]=v[pos[i]]
    # restore full emptying exactly
    return f,S.stats()['return_status'],-float(r['f'])*1e3
def totarget(cm,f,z):
    """recover the original point and rebalance rounding in the first supply arc"""
    f=f.copy()
    for sn in cm.S:
        for t in range(cm.T):
            L=[i for i in cm.outA.get((sn,t),[]) if z[i]>.5]
            if L: k=max(L,key=lambda i:f[i]); f[k]+=cm.D.sup[sn,t]-math.fsum(f[i] for i in L)
    x,A,g=cm.recover(f,z); return x
def writesol(nm,P,x,d='work/sol/'):
    os.makedirs(d,exist_ok=True); o=objective(P,x)
    with open(d+nm+'.sol','w') as h: h.write('objvar %.15g\n'%o+''.join('%s %.17g\n'%(P.vn[j],x[j]) for j in range(P.n) if x[j]))
def process(cm,m,sol,best,tag=''):
    d=m.data; n=len(cm.arcs); f=np.array([m.getSolVal(sol,v) for v in d['f']]); z=[round(m.getSolVal(sol,v)) for v in d['z']]; f=np.where(np.array(z)>0,f,0)
    A={(b,t):np.array([max(0,m.getSolVal(sol,d['A'][b,s,t])) for s in range(cm.nS)]) for b in cm.B for t in range(cm.T)}
    return finish(cm,f,z,A,best,tag)
def finish(cm,f,z,A,best,tag=''):
    out=[]
    try:
        import pol; b=pol.refine(cm,f,z)
        if b: out.append((b[0],b[1],'lp',b[2]))
    except Exception as e: print('   refine failed',repr(e)[:200],flush=True)
    try: x=totarget(cm,f,z); out.append((objective(cm.P,x),violation(cm.P,x),'raw',x))
    except Exception as e: pass
    ok=[o for o in out if o[1]<=1e-9]
    if not ok: print('   no clean point',[(o[0],o[1],o[2]) for o in out],flush=True); return best
    o=max(ok,key=lambda o:o[0])
    if best is None or o[0]>best+1e-7:
        fn='work/sol/'+cm.P.name+'.sol'; prev=-1e99
        if os.path.exists(fn): prev=float(open(fn).readline().split()[1])
        if o[0]>prev+1e-7: writesol(cm.P.name,cm.P,o[3])
        print('   POINT',cm.P.name,o[0],'viol %.1e'%o[1],o[2],tag,flush=True); return o[0]
    return best
def cleanz(cm,z,best,o):
    """a design whose point is not clean: solve again with the on/off choices fixed, tight tolerance and a small quality margin"""
    for marg in (0.,1e-7,1e-6,1e-5,1e-4,1e-3):
        m=build(cm,3,cutm=marg); m.hideOutput(); m.setParam('numerics/feastol',1e-9); m.setParam('limits/time',40)
        for q,a in zip(m.data['z'],z): m.chgVarLb(q,float(a) if a else 0.); m.chgVarUb(q,float(a))
        m.optimize()
        for s in m.getSols()[:2]: best=process(cm,m,s,best,'cleaned, margin %g, SCIP value %.4f'%(marg,o))
    return best
if __name__=='__main__':
    nm,tl,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); opt=sys.argv[4:]; t0=time.time(); cm=CM(nm); print(nm,'S',cm.nS,'B',len(cm.B),'D',len(cm.Dn),'T',cm.T,'arcs',len(cm.arcs),'distinct qualities',len(cm.q),'active cuts',{d:len(c) for d,c in cm.cuts.items()},flush=True)
    m=build(cm,seed,relax='relax' in opt); m.setParam('limits/time',tl); m.setParam('display/freq',2000); m.setParam('display/verblevel',3 if 'v' in opt else 1)
    if 'feas' in opt: m.setEmphasis(__import__('pyscipopt').SCIP_PARAMEMPHASIS.FEASIBILITY,quiet=True); m.setParam('limits/time',tl)
    best=None; pt='work/sol/'+nm+'.sol'
    if os.path.exists(pt) and 'nowarm' not in opt and 'relax' not in opt:
        d_={l.split()[0]:float(l.split()[1]) for l in open(pt)}; print('  warm start',d_['objvar'],'accepted',warm(cm,m,[d_.get(v,0.) for v in cm.P.vn]),flush=True)
    __import__('runinfo').show(m,seed,tl,opt) if 'v' in opt else None; m.optimize(); print('RESULT',nm,m.getStatus(),'bound',m.getDualbound(),'primal',m.getPrimalbound(),'nodes',m.getNNodes(),'%.0fs'%(time.time()-t0),opt,flush=True)
    if 'relax' not in opt:
        S_=m.getSols()[:10]; cand=[]
        for s in S_:
            d=m.data; cand.append((m.getSolObjVal(s),[round(m.getSolVal(s,v)) for v in d['z']])); best=process(cm,m,s,best)
        for o,z in cand[:4]:
            if best is None or o>best+1e-3*abs(best)*.01: best=cleanz(cm,z,best,o)
