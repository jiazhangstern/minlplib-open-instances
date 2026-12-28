"""testcuts.py PLANS.npz... : feasible plans against every family of rows of the class models (classes.py), and against many more cuts for the first delivery.  env OLDCUT=1: control, the error of fd.py before 2026-12-28 is put back
 Part A  cuts for the first delivery (fd.py: mkcut, rcut, rounded), directly with the flows of the plan: (1) all cuts used in the class models, (2) cuts made for this test: separation at points just outside, i.e. at the
         sums of a plan with some of its terms made smaller; each new cut on its own plan in all periods and on random other plans.
         Most of these points let tanks send more to the delivering tank than in the plan, above all tanks that were filled from it: only then the cuts contain what the source tanks received (the terms with the old error).
 Part B  the whole model of the class of the plan, exactly the rows of the proof (without the objective row): flows of the plan fixed, the other variables free; linear program for the smallest violation v common to all rows.
         Counted per family of rows: rows seen, inequalities that are tight (slack <= 1e-7) or nearly tight (<= 1 % of the largest coefficient), largest violation."""
import os; os.environ['LIGHT']='1'; os.environ.setdefault('NM','gabriel10'); from core import *; import classes as K, fd
TLB=float(os.environ.get('TLB','120')); RNG=np.random.default_rng(int(os.environ.get('SEED','1'))); T0=time.time(); TARGET=238.3797; m0=Model.solve; MB=float(os.environ.get('MAXB','1e9'))
if 'OLDCUT' in os.environ:      # the coefficient of the last group wins
    def coef(z,d,t,al,off=()):
        c={}
        for a,fl in zip(al,GR[z,d,t]):
            if a>1e-9: c.update({f:float(a) for f in fl if f not in off})
        return c
    fd.coef=coef
    def old(z,d,t,al,be,off=()): return (-1e-7,{('u',z,d,t):-be,**coef(z,d,t,al,off)},1e30)
    fd.mkcut=old; mkcut=old
PL=[]; KI=[]
for f in sys.argv[1:]:
    D=np.load(f)
    for x,k in zip(D['plans'],D['kind']): PL.append({j:float(x[i]) for i,j in enumerate(keep)}); KI.append(str(k))
ON=[{f:V[f] for f in SW if V[f]>1e-7} for V in PL]; UD=[{} for _ in PL]      # first period of a delivery
for p,o in enumerate(ON):
    for f in o:
        if f in dl: k=(dl[f],to[f]); UD[p][k]=min(UD[p].get(k,99),PER[f])
sent=sum(any(fr[f]=='T%d'%z and to[f][0]=='T' and PER[f]<t for f in o) for o,U in zip(ON,UD) for (z,d),t in U.items())
print('plans',len(PL),dict(Counter(KI)),'values %.2f to %.2f'%(min(map(total,PL)),max(map(total,PL))),'pairs (tank, customer)',sum(map(len,UD)),'of these the tank sent to another tank before its first delivery',sent,flush=True)
print('delivering tanks',dict(sorted(Counter(z for U in UD for z,_ in U).items())))
class Tab:
    def __init__(s): s.t=defaultdict(lambda:[0,0,0,0.,set(),0])
    def add(s,fam,slack,nrm,key,eq=False):
        r=s.t[fam]; r[0]+=1; r[3]=max(r[3],-slack); r[4].add(key); r[5]+=slack<-1e-6
        if not eq: r[1]+=slack<=1e-7; r[2]+=1e-7<slack<=.01*nrm
    def show(s,title):
        print(title); print('  %-66s %9s %8s %8s %8s %9s %s'%('family','checks','rows','tight','nearly','largest','broken')); 
        for f,r in sorted(s.t.items()): print('  %-66s %9d %8d %8d %8d %9.1e %d'%(f,r[0],len(r[4]),r[1],r[2],max(0.,r[3]),r[5]))
# ---------- part A
def ev(c,p):
    """slack of a cut a <= r x with the flows of plan p; u = 1"""
    o=ON[p]; s=0.
    for j,v in c[1].items():
        if isinstance(j,tuple): s+=v
    for f,x in o.items(): s+=c[1].get(f,0.)*x+c[1].get(SW[f],0.)
    return s-c[0],max(abs(v) for v in c[1].values())
A=Tab()
def direct(name,key,p,t):
    z,d,al,be,rs=key; c=mkcut(z,d,t,al,be) if rs is None else rcut(z,d,t,al,be,rs); s,n=ev(c,p); A.add(name+(' amounts' if rs is None else ' lots (rounded)'),s-(1e-7 if rs is None else 0.),n,(key,t)); return s
def lots(name,z,d,al,be,p,t):
    for c in rounded(z,d,t,al,be): s,n=ev(c,p); A.add(name+' lots (rounded)',s,n,KEY.pop(id(c)))
MOD={}
def model(c):
    """rows of the class as in the proof; keys of the first-delivery cuts in it"""
    if c in MOD: return MOD[c]
    MOD.clear(); fd.seen.clear()      # as in a new process: every class model gets all its cuts; only one model is kept in memory
    IN,TS,M,l,ph=K.setting(c); os.environ['PH']='t8:5' if 8 in TS else ''; got={}
    class Stop(Exception): pass
    def fake(s,tl,seed=1,threads=1,log=None,gap=1e-5,lp=False,start=None,**o):
        if lp: got['lp']=(s,list(s.rows)); return m0(s,tl,seed,threads,None,gap,True,None)
        got['m']=s; raise Stop
    Model.solve=fake; kk=[]; mk0,rc0=core_.mkcut,core_.rcut
    def m1(z,d,t,al,be,off=()): kk.append((z,d,tuple(al),be,None)); c_=mkcut(z,d,t,al,be,off); KEY.pop(id(c_),None); return c_
    def r1(z,d,t,al,be,s,off=()): kk.append((z,d,tuple(al),be,s)); c_=rcut(z,d,t,al,be,s,off); KEY.pop(id(c_),None); return c_
    fx0=core_.fixcut
    def f1(c_,m_):
        ky=KEY.get(id(c_)); kk.extend([ky] if ky else []); return fx0(c_,m_)
    core_.mkcut,core_.rcut,core_.fixcut=m1,r1,f1
    try: core_.runc('test',100,1,1,IN,TS,[{(z,d) for z in S for d in DD if (z,d) in VV} for S in M],TARGET,[] if l is None else [(float(l[0]),{('N','S10>T8'):1.},float(l[1]))],quiet=True)
    except Stop: pass
    finally: Model.solve=m0; core_.mkcut,core_.rcut,core_.fixcut=mk0,rc0,fx0
    if 'm' not in got: m=got['lp'][0]; m.rows=got['lp'][1]      # class closed by the linear program: its rows
    else: m=got['m']
    m.rows=[r for r in m.rows if not(r[0]==TARGET and r[2]>1e29)]; MOD[c]=(m,list(dict.fromkeys(kk)),(list(m.lb),list(m.ub),list(m.it),m.rows)); return MOD[c]
import core as core_
CL=[K.class_of({z for z,_ in U},sum(NAME[f]=='S10>T8' for f in o)) for o,U in zip(ON,UD)]; print('classes',dict(sorted(Counter(CL).items())),flush=True)
USED=list(dict.fromkeys(k for c in ([] if 'NOUSED' in os.environ else K.names()) for k in model(c)[1])); print('cuts for the first delivery in the 37 class models',len(USED),'(tank, customer, coefficients), each in all periods','%.0fs'%(time.time()-T0),flush=True)
for p,U in enumerate(UD):
    for key in USED:
        t0=U.get(key[:2])
        if t0 is not None:
            for t in range(t0,TT): direct('cuts of the class models:',key,p,t)
BY=defaultdict(list); [BY[k].append(p) for p,U in enumerate(UD) for k in U]
for p,U in enumerate(UD):
    for (z,d),t0 in U.items():
        v=np.array([sum(ON[p].get(f,0.) for f in fl) for fl in GR[z,d,t0]])
        src=FD[z,d].src; to_=[k for k,y in enumerate(src) if y[0]=='T' and any(to[f]==y and fr[f]=='T%d'%z and PER[f]<t0 for f in ON[p])]; tk=[k for k,y in enumerate(src) if y[0]=='T']; seen_=set()
        for h in range(40):
            w=v*(1-np.where(RNG.random(len(v))<RNG.choice([.2,.5,1.]),RNG.uniform(0,RNG.choice([.02,.2,1.]),len(v)),0.))
            if h>=8:      # as if source tanks (first of all those that got something from tank z itself) had sent more than they did: the cut must then use what they received
                L=to_ if to_ and RNG.random()<.7 else tk
                for k in RNG.choice(L,min(len(L),int(RNG.integers(1,4))),replace=False): w[k]+=RNG.uniform(0,2)
            r=FD[z,d].sep(w,1.)
            if r is None or r[2]<=1e-9 or r[0]<=1e-9: continue
            al,be=tuple(float(a) for a in r[1]),float(r[2]); k_=tuple(np.round(np.array(al)/be,6))
            if k_ in seen_: continue
            seen_.add(k_)
            for t in range(t0,TT): direct('cuts made for the test:',(z,d,al,be,None),p,t)
            lots('cuts made for the test:',z,d,al,be,p,t0)
            for p2 in RNG.choice(BY[z,d],min(4,len(BY[z,d])),replace=False): direct('cuts made for the test:',(z,d,al,be,None),int(p2),UD[p2][z,d]); lots('cuts made for the test:',z,d,al,be,int(p2),UD[p2][z,d])
    fd.KEEP.clear(); KEY.clear()
A.show('PART A, first delivery, %.0fs'%(time.time()-T0)); sys.stdout.flush()
# ---------- part B
def kd(j):
    if j in SW: return 'f'
    if j in BF: return 'b'
    if not isinstance(j,tuple): return 'inv'
    return 'st.'+str(j[1][0]) if j[0]=='st' else 't8.'+str(j[1]) if j[0]=='t8' else str(j[0])
def family(r):
    s={kd(j) for j in r}; h=lambda *k:bool(s&set(k))
    if any(k[:3]=='t8.' for k in s): return 'exact contents of tank 8: '+('limits of deliveries' if s=={'t8.x'} or s=={'b','t8.C'} or s=={'b','t8.r'} else 'send ratio' if s<={'t8.a','t8.r','t8.w','b','t8.C'} else 'balances and links')
    if 'u' in s and h('f','F','inv') : return 'first delivery (fd.py), amounts'
    if 'u' in s and h('b','N') and len(r)>2: return 'first delivery (fd.py), lots (rounded)'
    if 'u' in s: return 'first delivery: definition of u'
    if h('st.la','st.se'): return 'totals: mixing rule'
    if h('st.rem','st.af','st.lf'): return 'totals: state at the last delivery'
    if h('st.n','st.h'): return 'totals: state at the first delivery'
    if h('st.I','st.g'): return 'totals: contents of all tanks, limits of all deliveries'
    if h('fa','na'): return 'joint flows of the tanks without a schedule'
    if h('pre','dst','tin'): return 'lot counters over time'
    if h('y'): return 'a tank receives or sends'
    if h('F','N','st.u'): return 'totals: flow, lots'
    return 'time model: flows, switches, inventories'
B=Tab(); worst=[]; NOT=[]; UND=[]
for p in sorted(range(len(PL)),key=lambda p:CL[p]):
    V=PL[p]
    if time.time()-T0>MB: print('time limit, plans done in part B:',len(worst)); break
    m,_,(lb,ub,it,R0)=model(CL[p]); o=ON[p]
    def fl(d,e):
        tot=defaultdict(lambda:[0.,0])
        for f in SW:
            n=NAME[f]; x=o.get(f,0.); on=f in o; tot[n][0]+=x; tot[n][1]+=on
            if f in m.ix: i=m.ix[f]; m.lb[i]=max(0.,x-d)*on; m.ub[i]=(x+d)*on; i=m.ix[SW[f]]; m.lb[i]=m.ub[i]=float(on)
        for n,(x_,k_) in tot.items():
            if ('F',n) in m.ix: i=m.ix['F',n]; m.lb[i]=max(0.,x_-e); m.ub[i]=x_+e; i=m.ix['N',n]; m.lb[i]=m.ub[i]=float(k_)
    m.lb,m.ub,m.it,m.rows=list(lb),list(ub),list(it),R0; m.c=[0.]*len(lb); r=None
    for w in (1e-5,1e-4,1e-3):
        fl(w,100*w); r=m0(m,TLB,1,1,None,1e-3,mip_max_improving_sols=1)
        if 'DBG' in os.environ: print('    flows within',w,'integer variables free:',r[0],'solution found' if r[3] is not None else 'no solution found','%.0fs'%(time.time()-T0),flush=True)
        if r[3] is not None: break
    m.lb,m.ub=list(lb),list(ub); fl(0.,1e-12); n0=len(lb); m.var('viol',0.,10.,-1.); m.rows=[(a_,{**d_,'viol':1.},1e30) for a_,d_,b_ in R0 if a_>-1e29]+[(-1e30,{**d_,'viol':-1.},b_) for a_,d_,b_ in R0 if b_<1e29]; x=None
    if r[3] is not None:
        l2,u2,i2=list(m.lb),list(m.ub),list(m.it)
        for i,k_ in enumerate(it):
            if k_: m.lb[i]=m.ub[i]=float(round(r[3][i])); m.it[i]=0
        q2=m0(m,120,1,1,None,1e-5,True,None); x=q2[3]; m.lb,m.ub,m.it=l2,u2,i2
        if 'DBG' in os.environ: print('    exact flows, integer variables from that solution (linear program): smallest v',q2[0],None if x is None else float(x[n0]),flush=True)
    lowv=0.
    if x is None or x[n0]>1e-7:      # integer variables free; the bound of the solver tells whether v > 0 is proved
        q2=m0(m,2*TLB,1,1,None,1e-5,mip_abs_gap=1e-9,objective_target=-1e-8); lowv=99. if q2[0]=='Infeasible' else max(0.,-q2[2])
        if 'DBG' in os.environ: print('    exact flows, smallest v, integer variables free:',q2[0],'best v found',None if q2[3] is None else float(q2[3][n0]),'v proved to be at least',lowv,'%.0fs'%(time.time()-T0),flush=True)
        lowv=lowv
        if q2[3] is not None and (x is None or q2[3][n0]<x[n0]): x=q2[3]
    v=None if x is None else float(x[n0]); worst.append((v if v is not None else 99.,p))
    if v is None or v>1e-6: NOT.append(p) if lowv>1e-6 else UND.append(p); print('***' if lowv>1e-6 else '(undecided in the time limit)','plan',p,KI[p],CL[p],'value %.5f'%total(V),'smallest common violation found',v,'proved to be at least',lowv,flush=True); np.save('bad_%d.npy'%p,np.array([V[j] for j in keep]))
    if x is not None and v<=1e-6:
        ix=m.ix
        for k,(a_,d_,b_) in enumerate(R0):
            s=sum(w_*x[ix[j]] for j,w_ in d_.items()); n=max(abs(w_) for w_ in d_.values()); f_=family(d_)
            if a_==b_ or (a_>-1e29 and b_<1e29 and b_-a_<1e-6): B.add(f_+' (equations)',-abs(s-a_)+1e-9,n,(CL[p],k),True)
            else: B.add(f_,min(s-a_ if a_>-1e29 else 1e30,b_-s if b_<1e29 else 1e30),n,(CL[p],k))
    del m.ix['viol']
    if len(worst)%50==0: print('  part B',len(worst),'plans, largest common violation so far %.1e'%max(worst)[0],'%.0fs'%(time.time()-T0),flush=True)
B.show('PART B, all rows of the class models')
print('RESULT plans',len(PL),'in part B',len(worst),'| broken checks: part A',sum(r[5] for r in A.t.values()),'part B',sum(r[5] for r in B.t.values()),'| plans not in the model',len(NOT),'undecided',len(UND),'| largest common violation %.1e'%(max([w[0] for w in worst if w[1] not in NOT+UND] or [0.])),'%.0fs'%(time.time()-T0))
