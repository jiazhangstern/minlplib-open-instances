"""randomplans.py SECONDS SEED OUT.npz [START.npy...]: random feasible plans of different kinds, exact contents (SCIP on a small random part of the model, short), for testcuts.py.
 near    : random prices near a known plan
 tank    : a random tank gets free supplies and high prices for its deliveries; lots from supply 10 to tank 8 wanted or not wanted
 sendfirst: a tank is paid for sending to other tanks in the first periods and for deliveries later (the kind of plan that showed the error in fd.py)
 chain   : tank y -> tank z -> customer, y is refilled in between
 far     : as chain, and the connections of the start plan may move by two periods with prices of random sign
 Every plan is simulated afterwards; only plans without any quality violation above 1e-9 are kept.  Start plans: ../point_*.npy"""
import os,glob; os.environ.setdefault('NM','gabriel09'); from fd import *; import repair as RP
RP.keepbest=lambda *a:None
def pt(f): x=np.load(f); return {j:float(x[j]) for j in keep} if len(x)==P.n else {j:float(x[i]) for i,j in enumerate(keep)}
if __name__=='__main__':
    a=sys.argv; T0=time.time(); rng=np.random.default_rng(int(a[2])); P0=[pt(f) for f in (a[4:] or sorted(glob.glob('../point_*.npy')))]; fl=sorted(SW); out=[]; kind=[]; names=sorted(arc); KD=['near','tank','sendfirst','chain','far']; g0=dict(P.g)
    allf=lambda n:list(arc.get(n,{}).values()); some=lambda n,k:[f for f in rng.choice(allf(n),min(len(arc[n]),k),replace=False)] if n in arc else []
    can_=sorted({z for z,_ in VV})
    while time.time()-T0<float(a[1]):
        k=KD[len(kind)%5] if rng.random()<.5 else str(rng.choice(KD)); V0=P0[int(rng.integers(len(P0)))]; w=int(rng.integers(0,2)); g={j:v*(1+.4*rng.normal()) for j,v in g0.items()}; ex=[]
        def pay(n,v,lo=0,hi=TT):
            for t,f in arc.get(n,{}).items():
                if lo<=t<hi: g[f]=g.get(f,0.)+v
        for n in rng.choice(names,8,replace=False): ex+=some(n,4)
        z=(int(rng.choice([int(v) for v in os.environ['ZS'].split(',')])) if 'ZS' in os.environ else int(rng.choice(can_)) if rng.random()<2 else 8); d=str(rng.choice([e for y,e in VV if y==z])); D='T%d>%s'%(z,d); up=float(rng.choice([-30.,0.,30.]))
        if k!='near':
            for n in [D]+['S%d>T%d'%(i,z) for i in SUP]: ex+=allf(n)
            pay(D,100.)
            z2=int(rng.integers(NT))
            if z2!=z and rng.random()<.6: ex+=[f for e in DD for f in allf('T%d>%s'%(z2,e))]+[f for i in SUP for f in allf('S%d>T%d'%(i,z2))]; [pay('T%d>%s'%(z2,e),100.) for e in DD]
        if k in('sendfirst','chain','far'):
            ys=[int(y) for y in rng.choice([y for y in range(NT) if y!=z],2,replace=False)]
            for y in ys:
                if k=='sendfirst': ex+=[f for t,f in arc.get('T%d>T%d'%(z,y),{}).items() if t<2]; pay('T%d>T%d'%(z,y),float(rng.uniform(5,60)),0,2)
                else: ex+=allf('T%d>T%d'%(y,z)); pay('T%d>T%d'%(y,z),float(rng.uniform(5,60))); ex+=[f for i in SUP for f in allf('S%d>T%d'%(i,y))]
        if k=='far': w=2; g={j:(v if v>=50 else v*float(rng.normal())) for j,v in g.items()}
        P.g=g
        try: r=RP.repair([V0],w,float(os.environ.get('GEN','20')),int(rng.integers(1e6)),warm=[V0],extra=[int(f) for f in dict.fromkeys(ex)])
        finally: P.g=g0
        if r[3] is None: continue
        V={j:(0. if j in SW and v<=1e-7 else v) for j,v in r[3].items()}; st,_=simulate(V); bad=max([0.]+[max(a_*(st[y]@q[:,kq])-lim for y,kq,a_,lim in LIM[SW[f]]) for f in dl if V[f]>1e-7])
        if bad>1e-9 or any(P.residual(V)) if hasattr(P,'residual') else bad>1e-9: continue
        vec=np.array([V[j] for j in keep]); 
        if any(np.abs(vec-o).max()<1e-9 for o in out): continue
        out.append(vec); kind.append(k); np.savez_compressed(a[3],plans=np.array(out),kind=np.array(kind))
        if len(out)%10==0: print(len(out),'plans',dict(Counter(kind)),'%.0fs'%(time.time()-T0),flush=True)
