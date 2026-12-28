"""true plans of many kinds for a case mpbp_NN: (a) random goals: a small integer model without quality or with the limits, a random price on every transfer and filling and a random number of transfers, first solution; (b) one to six random changes of earlier plans; (c) the flows then go to a random corner (nonlinear program with a random linear goal) or to their best values.  Every plan is checked with violation() on the original model file.
from divplans import plans;  for f,z,v,kind in plans(cm,n,seconds,seed): ..."""
import sys,os,time; sys.path[:0]=['work','.']
from nlpph import *
import cls, nlpph as N_, nlpfix as F_
N_.nlpph.__defaults__=N_.nlpph.__defaults__[:-1]+(3.,)          # at most 3 seconds per nonlinear program
def rgoal(cm,n,rng,sec):
    one=n in('33','34'); Ts=max(t for s in cm.S for t in range(cm.T) if cm.D.sup[s,t]>0)
    if one:
        import lean; L=lean.data(cm)['L']; T=int(rng.integers(26,70)); m=lean.build(cm,[[L-.0005],[L-.03,L-.0005],[L-.06,L-.03,L-.01,L-.001]][rng.integers(3)],True,extra=['T:%d:%d'%(T-3,T+3)])
    else: T=int(rng.integers(30,75)); m=cls.buildc(cm,'0' if rng.random()<.2 else '/'.join(['mL']*len(quals(cm))),extra=('T:%d:%d'%(T-3,T+3),),th=1e-5); m.const=0.; m.var(1,1,0.)
    keep=list(m.z); k=rng.integers(3); s=float(rng.choice([0.,30.,200.])); m.c=[0.]*len(m.c)
    for i in keep: m.c[m.z[i]]=float(rng.normal(-s/2 if k==0 else 0. if k==1 else s/4,50.)); m.c[m.f[i]]=float(rng.normal(0.,1.))*(rng.random()<.5)
    h=m.model()
    for a,b in (('output_flag',False),('threads',1),('time_limit',sec),('mip_rel_gap',.4),('random_seed',int(rng.integers(10**6)))): h.setOptionValue(a,b)
    h.run(); x=np.array(h.getSolution().col_value)
    if not len(x) or h.getInfo().primal_solution_status!=2: return None
    z=[0]*len(cm.arcs); f=np.zeros(len(z))
    for i in keep: z[i]=int(x[m.z[i]]>.5); f[i]=x[m.f[i]] if z[i] else 0.
    return f,z
def change(cm,f0,z0,rng,k):
    z=list(z0); g=np.array(f0,float); al=[i for i,a in enumerate(cm.arcs) if a[3]<cm.T and a[6]>=a[5] and a[6]>0 and (a[1] not in cm.S or cm.D.sup[a[1],a[3]]>0)]; on=[i for i in al if z[i]]
    for _ in range(int(rng.integers(0,k+1))): i=on[rng.integers(len(on))]; z[i]=0; g[i]=0.
    for _ in range(int(rng.integers(1,k+1))):
        i=al[rng.integers(len(al))]; a=cm.arcs[i]
        if any(z[j] and cm.arcs[j][3]==a[3] and (cm.arcs[j][2]==a[1] or cm.arcs[j][1]==a[2]) for j in al): continue
        z[i]=1; g[i]=max(g[i],a[5])
    return g,z
def move(cm,f0,z0,rng,k):
    """moves k transfers: same tanks in a neighbouring period, or the same start in the same period to another place"""
    z=list(z0); g=np.array(f0,float); on=[i for i in range(len(z)) if z[i]]
    for _ in range(k):
        i=int(rng.choice(on)); a=cm.arcs[i]; J=[j for j,b in enumerate(cm.arcs) if not z[j] and b[6]>0 and ((b[1],b[2])==(a[1],a[2]) and abs(b[3]-a[3])<=2 or b[1]==a[1] and b[3]==a[3])]
        if J and z[i]: j=int(rng.choice(J)); z[i]=0; z[j]=1; g[j]=max(g[i],cm.arcs[j][5]) if g[j]<=0 else g[j]; g[i]=0.
    return g,z
def corner(cm,f,z,rng):
    """flows of the same transfers for a random linear goal"""
    c=np.array(cm.c,float).copy(); old=cm.c
    try: cm.c=rng.normal(0.,1.,len(c))*(rng.random(len(c))<.6)*20; r=nlp(cm,f,z,1,int(rng.integers(10**6)),tl=3.)
    finally: cm.c=old
    return (r[1],z) if r else None
def true(cm,n,f,z,rng,_):
    """true flows for the transfers z"""
    z=[int(v) for v in z]
    if n in('33','34'):
        r=full(cm,f,z,1,int(rng.integers(10**6)))
        if not r or not r[2]: return None
        x=r[2][2]; return np.array([x[a[0]] for a in cm.arcs]),[round(x[a[4]]) for a in cm.arcs]
    r=nlp(cm,f,z,2,int(rng.integers(10**6)),tl=4.); return (r[1],z) if r else None
def plans(cm,n,tl,seed,file='work/sol/mpbp_%s.sol',vtol=1e-6):
    rng=np.random.default_rng(seed); t0=time.time(); f,z=loadsol(cm,file%n); P=[(np.array(f,float),list(map(int,z)))]; W_=[1e9]; seen=set(); x,_,_=cm.recover(np.array(f,float),list(map(int,z))); v=float(objective(cm.P,x)); seen.add(round(v,4)); yield P[0][0],P[0][1],v,'best'
    import glob
    for fn in sorted(glob.glob(os.environ.get('CENTRES',''))) if os.environ.get('CENTRES') else ():          # true flows of stored relaxed plans as further starting points
        if time.time()-t0>tl/3: break
        q=np.load(fn)
        try: q=true(cm,n,q['f'],[int(v>.5) for v in q['z']],rng,False)
        except Exception: continue
        if not q: continue
        x,_,_=cm.recover(np.array(q[0],float),q[1]); v=float(objective(cm.P,x))
        if violation(cm.P,x)>vtol or round(v,3) in seen: continue
        seen.add(round(v,3)); P.append((np.array(q[0],float),q[1])); W_.append(v); yield P[-1][0],q[1],v,'stored'
    while time.time()-t0<tl:
        u=rng.random(); good=float(os.environ.get('GOOD','0'))          # GOOD=V: only small changes of plans worth at least V, with their best flows
        if good: G_=[p for p,w in zip(P,W_) if w>=good]; kind='near'; q=move(cm,*G_[rng.integers(len(G_))],rng,int(rng.integers(1,4)))
        elif u<.45: kind='goal'; q=rgoal(cm,n,rng,8.)
        else: kind='change'; b=P[rng.integers(len(P))]; q=change(cm,*b,rng,int(rng.integers(1,5)))
        if q is None: continue
        try: q=true(cm,n,*q,rng,False) if not good else (lambda r,z:(r[1],z) if r else None)(nlp(cm,np.where((np.array(q[1])>0)&(q[0]<=0),10.,q[0]),q[1],2,int(rng.integers(10**6)),tl=5.),q[1])
        except Exception: continue
        if not q: continue
        L=[(*q,'')]
        for _ in range(1 if good else 3):          # and up to three random corners of the same transfers
            try: c=corner(cm,*q,rng)
            except Exception: c=None
            if c: L.append((*c,'/corner'))
        for f,z,co in L:
            x,_,_=cm.recover(np.array(f,float),z)
            if violation(cm.P,x)>vtol: continue
            v=float(objective(cm.P,x))
            if round(v,3) in seen: continue
            seen.add(round(v,3)); P.append((np.array(f,float),z)); W_.append(v); yield P[-1][0],z,v,kind+co
