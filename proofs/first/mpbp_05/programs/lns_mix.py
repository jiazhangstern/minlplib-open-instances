"""neighbourhood search that mixes two kinds of steps: (a) the restriction with quality levels (lns_hi.py), (b) the relaxation with quality thresholds (cls.py), every design found by it gets its best flows from Ipopt (nlpfix.py).
python work/lns_mix.py NN SECONDS SEED [start=FILE.sol|FILE.npz] [drop=V] [tls=V] [out=share of steps (b)]"""
import sys; sys.path[:0]=['work','.']
from nlpph import *
import highspy
def supend(cm): return max(t for s in cm.S for t in range(cm.T) if cm.D.sup[s,t]>0)
def outer(cm,z,free,cut,tl,seed,spec,near=None,ph=False):
    """solutions of the relaxation in the neighbourhood, best first"""
    Ts=supend(cm); m=buildc(cm,spec,False,False,(),{i for i,a in enumerate(cm.arcs) if z[i] or i in free or ph and a[3]>Ts},th=1e-4,ph=ph)
    for i in m.keep:
        if i not in free: m.l[m.z[i]]=m.u[m.z[i]]=float(z[i])
    if near: m.row([(m.z[i],-1. if z[i] else 1.) for i in m.keep],-inf,near-sum(1 for i in m.keep if z[i]))
    m.row([(k,c) for k,c in enumerate(m.c) if c],cut,inf); h=m.model(); h.setOptionValue('output_flag',False); h.setOptionValue('time_limit',tl); h.setOptionValue('random_seed',seed); h.setOptionValue('threads',1); h.setOptionValue('mip_rel_gap',1e-4); S=[]
    def cb(kind,msg,out,inp,user):
        x=np.array(out.mip_solution)
        if len(x)>=len(m.c): S.append(design(cm,m,x))
    h.setCallback(cb,None); h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution); h.run(); return h.modelStatusToString(h.getModelStatus()),S[::-1]
def specs(cm,Q,rng,V=None):
    """thresholds: every limit, now and then a random value or qualities that occur in the present tanks (V)"""
    nl=max(layers(cm).values())+1; R=[]
    for qs,U in Q:
        lo,hi=min(qs),max(qs); v=sorted({u for u in U if u<hi}|{round(float(rng.uniform(lo,hi)),3) for _ in range(int(rng.integers(0,2)))}|{round(u-abs(float(rng.normal(0,.05)))*(u-lo),4) for u in U if u<hi and rng.random()<.6}|({round(float(x),4) for x in rng.choice(V[len(R)],int(rng.integers(0,3)))} if V and len(V[len(R)]) else set())); v=[x for x in v if lo<x<hi]; e='m'+','.join('%.10g'%x for x in v); R.append(';'.join([e]*(nl-1)+['' if nl>1 else e]) if nl>1 else e)
    return '/'.join(R)
def main(cm,f,z,tl,seed,drop=0.,tls=12.,share=.5,store=True,ball=.2,K0=20,ph=False):
    Ts=supend(cm); t0=time.time(); rng=np.random.default_rng(seed); Q=quals(cm); Qm=qualm(cm); cur=value(cm,f,z); best=(cur,np.array(f),list(z)); fr={'in':.35,'out':.35}; stat={}; seen=set(); stored=float(open('work/sol/%s.sol'%cm.P.name).readline().split()[1]); fail=0
    if store and cur>stored+1e-6: stored=max(stored,finish(cm,np.array(f),z,None,stored,'start'))
    while time.time()-t0<tl:
        b2=float(open('work/sol/%s.sol'%cm.P.name).readline().split()[1])
        if b2>best[0]+1e-6 and rng.random()<.1: f,z=loadsol(cm,'work/sol/%s.sol'%cm.P.name); cur=value(cm,f,z); best=(cur,f,z)
        if fail>60: f,z=best[1],best[2]; cur=best[0]; fail=0
        mode='out' if rng.random()<share else 'in'; kind,free=nbh(cm,z,rng,fr[mode]); near=None
        if mode=='out' and rng.random()<ball: kind='ball'; free=set(range(len(z))); near=int(rng.integers(4,K0))
        V=[[x for x in v.values() if x is not None and x>0] for v in quality(cm,f,z,Q)] if mode=='out' else None; d=drop*cur*float(rng.random())**2 if drop else 0.; cand=[]; t1=time.time()
        try:
            if mode=='in':
                C=levels(cm,f,z,Qm,rng,int(rng.integers(0,3)))
                if ph: free={i for i in free if cm.arcs[i][3]<=supend(cm)}
                st,v,f2,z2=solve(cm,Qm,C,z,free,cur-d+.02,tls,int(rng.integers(1,10**6)),allow=allowed(cm,f,z,Qm,C,rng,int(rng.integers(0,4))),ph=supend(cm) if ph else False)
                if v is not None and ph: st_,v,f2,z2=addlate(cm,f2,z2,0.,6.,True)
                if v is not None: cand=[(f2,z2)]
            else:
                if ph and near is None: free={i for i in (free if len(free) else free) if cm.arcs[i][3]<=supend(cm)}
                st,cand=outer(cm,z,free,cur-d+.02,tls*(4 if near else 1),int(rng.integers(1,10**6)),specs(cm,Q,rng,V),near,ph); cand=cand[:6]
        except KeyError: continue
        g=False
        for f2,z2 in cand:
            k=tuple(z2) if not ph or mode=='in' else tuple(v if cm.arcs[i][3]<=Ts else 0 for i,v in enumerate(z2))
            if k in seen: continue
            seen.add(k)
            if ph and mode=='out': p=full(cm,f2,z2,3,0,cur-d); p=p and p[2]
            else:
                p=nlp(cm,f2,z2,1,0) if sum(z2) else None
                if p is None and mode=='out': continue
                p=polish(cm,p[1] if p else f2,z2)
            if not p: continue
            if p[0]>cur-d and (p[0]>cur+1e-6 or rng.random()<.5):
                x=p[2]; g=g or p[0]>cur+1e-6; f=np.array([x[a[0]] for a in cm.arcs]); z=[round(x[a[4]]) for a in cm.arcs]; cur=p[0]
                if cur>best[0]+1e-6:
                    print('%.0fs'%(time.time()-t0),mode,kind,len(free),'best %.4f'%cur,'transfers',sum(z),flush=True); best=(cur,f.copy(),list(z)); fail=0
                    if store and cur>stored+1e-6: stored=max(stored,finish(cm,f,z,None,stored,'lns_mix'))
        if time.time()-t0>300*(stat.get('n',0)+1): stat['n']=stat.get('n',0)+1; print('  %.0fs'%(time.time()-t0),{k:round(v,2) for k,v in fr.items()},'steps, timeouts, gains:',{'/'.join(k):v for k,v in stat.items() if k!='n'},flush=True)
        fail+=not g; s=stat.setdefault((mode,str(kind)),[0,0,0]); s[0]+=1; s[1]+=st=='Time limit reached'; s[2]+=g
        fr[mode]=max(.08,fr[mode]*.93) if st=='Time limit reached' and not g else min(1.2,fr[mode]*1.04) if not g else fr[mode]
    print('LNS_MIX',cm.P.name,'seed',seed,'best %.4f'%best[0],fr,{k:v for k,v in stat.items() if k!='n'},flush=True); return best
if __name__=='__main__':
    n,tl,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); o=dict(q.split('=') for q in sys.argv[4:] if '=' in q); cm=CM('mpbp_'+n); fn=o.get('start','work/sol/mpbp_%s.sol'%n)
    if fn[-3:]=='npz': q=np.load(fn); f,z=q['f'],[int(v>.5) for v in q['z']]
    else: f,z=loadsol(cm,fn)
    print('start %.4f'%value(cm,f,z),flush=True); main(cm,f,z,tl,seed,float(o.get('drop','0')),float(o.get('tls','12')),float(o.get('out','.5')),ball=float(o.get('ball','.2')),K0=int(o.get('K','20')),ph='ph' in sys.argv)
