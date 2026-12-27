"""search near the best plan: the relaxation (cls.py) with a fixed number of transfers and at most K changes of the present plan; every plan found gets its true best flows (Ipopt, exact clean-up, violation()); plans already seen are excluded by a row.
QMARGIN=0 python work/ball.py NN SECONDS SEED [ph] [tls=60] [drop=0] [K=4,6,8] [dT=0,0,-1,1] [start=FILE.npz]"""
import sys; sys.path[:0]=['work','.']
from nlpph import *
from check_relax import shift
from lns_mix import specs,supend
import highspy
def ball(cm,z,K,T,cut,tl,seed,spec,seen,ph,th):
    m=buildc(cm,spec,False,True,['T:%d:%d'%(T,T)],th=th,ph=ph); kp=list(m.keep)
    if any(z[i] and (not ph or cm.arcs[i][3]<=supend(cm)) and i not in m.z for i in range(len(z))): return 'plan not in the model',[]
    n1=sum(1 for i in kp if z[i]); m.row([(m.z[i],-1. if z[i] else 1.) for i in kp],-inf,K-n1)
    for s in seen:
        if sum(1 for i in kp if (i in s)!=bool(z[i]))<=K: m.row([(m.z[i],-1. if i in s else 1.) for i in kp],1-len(s),inf)
    m.row([(k,c) for k,c in enumerate(m.c) if c],cut,inf); h=m.model(); S=[]
    for o,v in (('output_flag',False),('time_limit',tl),('random_seed',seed),('threads',1),('mip_rel_gap',1e-4)): h.setOptionValue(o,v)
    def cb(kind,msg,out,inp,user):
        x=np.array(out.mip_solution)
        if len(x)>=len(m.c): S.append((float(np.dot(np.array(m.c),x[:len(m.c)])),)+design(cm,m,x))
    h.setCallback(cb,None); h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution); h.run(); return h.modelStatusToString(h.getModelStatus()),S[::-1]
if __name__=='__main__':
    n,tl,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); o=dict(q.split('=') for q in sys.argv[4:] if '=' in q); ph='ph' in sys.argv; cm=CM('mpbp_'+n); Q=quals(cm); rng=np.random.default_rng(seed); Ts=supend(cm) if ph else 10**6; t0=time.time(); sol='work/sol/mpbp_%s.sol'%n
    tls=float(o.get('tls','60')); drop=float(o.get('drop','0')); KS=[int(k) for k in o.get('K','4,6,8').split(',')]; DT=[int(k) for k in o.get('dT','0,0,-1,1').split(',')]; seen=[]; it=0; hist={}
    stored=float(open(sol).readline().split()[1]); f,z=loadsol(cm,sol) if 'start' not in o else (lambda q:(q['f'],[int(v>.5) for v in q['z']]))(np.load(o['start'])); f,z=shift(cm,f,z); cur=value(cm,f,z); best=cur; print('start %.4f stored %.4f'%(cur,stored),flush=True)
    while time.time()-t0<tl:
        b2=float(open(sol).readline().split()[1])
        if b2>best+1e-6 or it%12==11: f,z=shift(cm,*loadsol(cm,sol)); cur=best=b2; stored=b2
        it+=1; T=sum(1 for i in range(len(z)) if z[i] and cm.arcs[i][3]<=Ts); K=int(rng.choice(KS)); dt=int(rng.choice(DT)); d=drop*cur*float(rng.random()); t1=time.time()
        st,S=ball(cm,z,K,T+dt,cur-d+.02,tls,int(rng.integers(1,10**6)),specs(cm,Q,rng),seen,ph,1e-4); ev=[]
        for v,f2,z2 in S[:6]:
            k=frozenset(i for i in range(len(z2)) if z2[i] and cm.arcs[i][3]<=Ts)
            if k in seen: continue
            seen.append(k)
            if ph: p=full(cm,f2,z2,3,0,cur-d); p=p and p[2]
            else: p=nlp(cm,f2,z2,1,0); p=p and polish(cm,p[1],z2)
            ev.append((v,p[0] if p else None,p))
        ok=[e for e in ev if e[1] is not None and e[1]>cur-d]; g=False
        if ok:
            e=max(ok,key=lambda q:q[1])
            if e[1]>cur+1e-6 or drop:
                g=e[1]>best+1e-6; x=e[2][2]; f=np.array([x[a[0]] for a in cm.arcs]); z=[round(x[a[4]]) for a in cm.arcs]; cur=e[1]
                if g and cur>stored+1e-6: stored=max(stored,finish(cm,f,z,None,stored,'ball')); print('%.0fs best %.4f T %d K %d'%(time.time()-t0,cur,T+dt,K),flush=True)
                best=max(best,cur); f,z=shift(cm,f,z)
        s=hist.setdefault((K,dt),[0,0,0,0]); s[0]+=1; s[1]+=st=='Infeasible'; s[2]+=st=='Time limit reached'; s[3]+=g
        print('  %.0fs K %d dT %+d %s %.0fs plans'%(time.time()-t0,K,dt,st,time.time()-t1),[(round(a,1),b and round(b,1)) for a,b,_ in ev],'cur %.2f'%cur,flush=True)
    print('BALL mpbp_'+n,'seed',seed,'best %.4f'%best,'runs, exhausted, timeouts, gains by (K,dT)',hist,flush=True)
