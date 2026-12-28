"""tank.py: cuts from the contents of ONE tank.  Linked quantities x_k (linear in the variables of the flow model): supplies in, transfers in (one per origin), deliveries and their switches, sum of transfers out, mode, inventory, and for each origin y the
 total received and sent so far.  LP: smallest L1 change of the x_k that a content (envelopes) allows; its dual gives  sum pi_k x_k <= r  for all plans."""
from gbm import *
TT=1+max(t for _,t in TP.values()); ST={(TP[z][0],TP[z][1]):z for z in nd}
arc=defaultdict(dict)
for f in SW: arc[NAME[f]][PER[f]]=f
INTO=defaultdict(lambda:defaultdict(list)); OUTOF=defaultdict(lambda:defaultdict(list))
for f in SW:
    if to[f][0]=='T': INTO[int(to[f][1:])][PER[f]].append(f)
    if fr[f][0]=='T': OUTOF[int(fr[f][1:])][PER[f]].append(f)
class Tank:
    def __init__(s,z,smart=True):
        s.z=z; s.K=[]; s.ex=[]; m=Model(); cs=range(ns); a0,lot=ini[z]; s.kx={}
        def link(n,e,u): s.kx[n]=len(s.K); s.K.append(n); s.ex.append(e); m.var(n,0.,u); return n
        for t in range(TT):
            for i in cs: m.var(('p',t,i),0.,1.)
            m.row(1.,{('p',t,i):1. for i in cs},1.); link(('I',t),{nd[ST[z,t]][3]:1.},2.); link(('Y',t),{('y',ST[z,t]):1.},1.)
            for i in cs:
                if t==0: v=float(i==a0); m.row(-1e30,{('p',t,i):1.,('Y',t):-1.},v); m.row(v,{('p',t,i):1.,('Y',t):1.},1e30)
                else: m.row(-1e30,{('p',t,i):1.,('p',t-1,i):-1.,('Y',t):-1.},0.); m.row(0.,{('p',t,i):1.,('p',t-1,i):-1.,('Y',t):1.},1e30)
        def flow(n,x,t,u):
            for i in cs: m.var((n,i),0.,u)
            d={(n,i):1. for i in cs}; d[x]=-1.; m.row(0.,d,0.)
            if t is not None:
                for i in cs: m.row(-1e30,{(n,i):1.,('p',t,i):-u},0.); m.row(-u,{(n,i):1.,('p',t,i):-u,x:-1.},1e30)
        for t in range(TT): flow(('Ic',t),('I',t),t,2.)
        for y in range(NT):
            if y!=z and smart and 'T%d>T%d'%(y,z) in arc:
                ci,co={},{}
                for t in range(1,TT):
                    ci=dict(ci); co=dict(co); ci.update({f:1. for f in INTO[y][t-1]}); co.update({f:1. for f in OUTOF[y][t-1]}); link(('ci',y,t),ci,99.); link(('co',y,t),co,99.)
        for t in range(TT):
            e=[{(('Ic',t),i):1.} for i in cs]; rhs=[0.]*ns
            if t==0: rhs[a0]=lot
            else:
                for i in cs: e[i][(('Ic',t-1),i)]=-1.
            for i in SUP:
                if t in arc.get('S%d>T%d'%(i,z),{}): n=link(('S',i,t),{arc['S%d>T%d'%(i,z)][t]:1.},1.); e[i][n]=-1.; m.row(-1e30,{n:1.,('Y',t):-1.},0.)
            for y in range(NT):
                f=arc.get('T%d>T%d'%(y,z),{}).get(t) if y!=z else None
                if f is None: continue
                n=link(('T',y,t),{f:1.},1.); b,ay=ini[y]; m.row(-1e30,{n:1.,('Y',t):-1.},0.)
                if t==0: e[b][n]=e[b].get(n,0.)-1.; continue
                if smart:       # own lot of y, supplies, rest (free): shares limited by what y has received and sent
                    w=('W',y,t); m.var((w,'own'),0.,1.); m.var((w,'o'),0.,1.); m.row(0.,{(w,'own'):1.,(w,'o'):1.,n:-1.},0.); e[b][(w,'own')]=e[b].get((w,'own'),0.)-1.
                    d={(('W',y,u),'o'):1. for u in range(1,t+1) if u in arc['T%d>T%d'%(y,z)]}; d['ci',y,t]=-1.; m.row(-1e30,d,0.); m.row(ay/2-ay/2,{(w,'own'):1.,('co',y,t):.5,n:-ay/2},1e30)
                    for i in cs: m.var((w,i),0.,1.); e[i][(w,i)]=e[i].get((w,i),0.)-1.
                    d={(w,i):1. for i in cs}; d[w,'o']=-1.; m.row(0.,d,0.)
                else:
                    w=('W',y,t); flow(w,n,None,1.)
                    for i in cs: e[i][(w,i)]=-1.
            for d_ in CN:
                f=arc.get('T%d>%s'%(z,d_),{}).get(t) if d_[0]=='D' else None
                if f is None: continue
                n=link((d_,t),{f:1.},1.); bn=link(('b'+d_,t),{SW[f]:1.},1.); m.row(-1e30,{n:1.,bn:-1.},0.); m.row(-1e30,{bn:1.,('Y',t):1.},1.)
                if t==0: e[a0][n]=1.; continue
                flow(('Dc',d_,t),n,t-1,1.)
                for i in cs: e[i][(('Dc',d_,t),i)]=1.
                for _,kq,a,lim in LIM[SW[f]]:
                    w={i:a*q[i,kq]-lim for i in cs}; M_=max(w.values()); w={i:v for i,v in w.items() if abs(v)>1e-12}
                    if M_>1e-12:
                        d={('p',t-1,i):v for i,v in w.items()}; d[bn]=M_; m.row(-1e30,d,M_); m.row(-1e30,{(('Dc',d_,t),i):v for i,v in w.items()},0.); d={(('Ic',t-1),i):v for i,v in w.items()}; d[bn]=2*M_; m.row(-1e30,d,2*M_); d={(('Ic',t),i):v for i,v in w.items()}; d[bn]=2*M_; m.row(-1e30,d,2*M_)
            fo=[f for f in OUTOF[z][t] if f not in dl]
            if fo:
                n=link(('O',t),{f:1. for f in fo},2.)
                if t==0: e[a0][n]=1.
                else:
                    flow(('Oc',t),n,t-1,2.)
                    for i in cs: e[i][(('Oc',t),i)]=1.
            for i in cs: m.row(rhs[i],e[i],rhs[i])
        s.m=m; nk=len(s.K); s.first=len(m.rows)
        for k,n in enumerate(s.K): m.var(('+',k),0.,1e30,-1.); m.var(('-',k),0.,1e30,-1.); m.row(0.,{n:1.,('+',k):-1.,('-',k):1.},0.)
        s.h=None
    def value(s,x,ix): return np.array([sum(c*x[ix[j]] for j,c in e.items()) for e in s.ex])
    def separate(s,v):
        """returns (distance, pi, r): pi.x <= r for all plans, violated by v"""
        if s.h is None: s.m.solve(100,lp=True); s.h=s.m.h; s.h.setOptionValue('time_limit',1e9)
        nk=len(s.K); id_=np.arange(s.first,s.first+nk,dtype=np.int32); s.h.changeRowsBounds(nk,id_,v.astype(float),v.astype(float)); s.h.run()
        if s.h.getModelStatus()!=highspy.HighsModelStatus.kOptimal: s.h.clearSolver(); s.h.run()
        if s.h.getModelStatus()!=highspy.HighsModelStatus.kOptimal: return None
        d=-s.h.getInfo().objective_function_value; pi=-np.array(s.h.getSolution().row_dual)[s.first:s.first+nk]; return d,pi,float(pi@v-d)       # distance = max(-obj); d(v)>=pi v + const
    def core(s,n=24,seed=0):
        """mean of random vertices of the contents polytope (linked quantities)"""
        f=OUT+'core_%s_%d.npy'%(NM,s.z)
        if os.path.exists(f): s.co=np.load(f); return s.co
        rng=np.random.default_rng(seed+s.z); s.separate(np.zeros(len(s.K))); h=highspy.Highs(); h.setOptionValue('output_flag',False); h.passModel(s.h.getLp()); N=len(s.m.ub); nk=len(s.K); kc=np.array([s.m.ix[n_] for n_ in s.K]); X=[]
        rid=np.arange(s.first,s.first+nk,dtype=np.int32); h.changeRowsBounds(nk,rid,-1e30*np.ones(nk),1e30*np.ones(nk)); w=np.array([1. if n_[0] in('D1','D2') else .6 if n_[0] in ('bD1','bD2') else .15 if n_[0] in('ci','co') else .3 for n_ in s.K])
        for _ in range(n):
            c=np.zeros(N); c[kc]=w*rng.normal(loc=np.where(w>=.6,.4,0.),size=nk); h.changeColsCost(N,np.arange(N,dtype=np.int32),c); h.run()
            if h.getModelStatus()==highspy.HighsModelStatus.kOptimal: X.append(np.array(h.getSolution().col_value)[kc])
        s.co=np.mean(X,0); np.save(f,s.co); return s.co
    def deep(s,v,eps=(.5,.25,.1,.03)):
        """cut that separates v, taken at a point moved towards the core"""
        c=s.core()
        for e in eps:
            r=s.separate((1-e)*v+e*c)
            if r is not None and r[0]>1e-6 and r[1]@v-r[2]>1e-3*max(1,np.abs(r[1]).max()): return float(r[1]@v-r[2]),r[1],r[2]
        return s.separate(v)
    def cut(s,pi,r,eps=1e-7):
        a=defaultdict(float)
        for c,e in zip(pi,s.ex):
            if abs(c)>1e-9:
                for j,w in e.items(): a[j]+=c*w
        return (-1e30,{j:float(c) for j,c in a.items() if abs(c)>1e-9},r+eps)
if __name__=='__main__':
    t0=time.time(); T_={z:Tank(z) for z in (8,13)}; print('columns',len(T_[8].m.ub),'rows',len(T_[8].m.rows),'linked',len(T_[8].K),'%.1fs'%(time.time()-t0))
    def vec(V): X,_=lagcheck(None,V); return X
    for fn in ('best_gabriel10.npy'):
        x=np.load(fn); V={j:float(x[j]) for j in keep} if len(x)==P.n else {j:float(x[i]) for i,j in enumerate(keep)}; X=vec(V); idn={j:j for j in X}
        for z in T_: t1=time.time(); d=T_[z].separate(T_[z].value(X,idn)); print(os.path.basename(fn),'T%d'%z,'distance',None if d is None else round(d[0],6),'terms',int((abs(d[1])>1e-9).sum()),'%.2fs'%(time.time()-t1),[b for b in simulate(V)[1] if b[0].startswith('T%d>'%z) and b[3]>1e-6][:3],flush=True)
