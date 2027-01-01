"""harder control of the exclusions from the linear program WITH quality (probe.askq): good true plans and their neighbours; a part with many (50 to 99 %) of the true answers of the plan, so that the linear bound comes close to the value of the plan and many sides are excluded; the target is a little BELOW the value.  In half of the parts the exclusions of probe.probe are left out, so that askq has to find them itself.  No exclusion may contradict the plan, no bound may lie below its value.
python work/check_askq2.py NN SECONDS SEED PLAN.npz...     env as in the series (FEN, LEVELS, MC, SLK); WRONG=1: control of this control, the target is put 20 ABOVE the value, then contradictions must appear"""
import sys,os,time; sys.path[:0]=['work','.']
from check_case import *
from check_relax import shift
import esc30, probe, case30 as C, ctree as X, cls
from nlpfix import nlp
n,tl,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); assert os.environ.get('FEN'); up=os.environ.get('WRONG')=='1'
cm=CM('mpbp_'+n); rng=np.random.default_rng(seed); B1,FT,lim,Lt=C.info(cm); Q=quals(cm); D=X.LEV.split('#')[0].split('|'); KEEP=set(esc30.model(cm,'0').keep); P=[]; seen=set(); t0=time.time()
def good(f,z):
    f2,z2=shift(cm,f,z); x2,_,_=cm.recover(f2,z2)
    if violation(cm.P,x2)>1e-6 or any(z2[i] and i not in KEEP for i in range(len(z2))): return None
    return float(objective(cm.P,x2)),f2,[int(v) for v in z2]
for c in sys.argv[4:]:
    q=np.load(c); g=good(np.array(q['f'],float),[int(v>.5) for v in q['z']]); g and P.append(g)
P=list({round(p[0],3):p for p in P}.values()); print('plans at the start',len(P),'values %.1f to %.1f'%(min(p[0] for p in P),max(p[0] for p in P)),flush=True)
al=[('Y',b,t) for b in cm.B for t in FT[b] if t<=Lt[b]]+[('Z',a[1],a[3],a[2]) for i,a in enumerate(cm.arcs) if i in KEEP]
k=bad=ne=nq=np_=pn=sides=0; S=[]; vs=set(); T_={}; cls.SLACK=True
while time.time()-t0<tl:
    v2,f2,z2=P[rng.integers(len(P))]
    if rng.random()<.6:          # neighbour: one or two transfers moved, best flows
        z=list(z2); on=[i for i in range(len(z)) if z[i]]
        for _ in range(int(rng.integers(1,3))):
            i=int(rng.choice(on)); a=cm.arcs[i]; J=[j for j,b in enumerate(cm.arcs) if not z[j] and b[6]>0 and ((b[1],b[2])==(a[1],a[2]) and abs(b[3]-a[3])<=2 or b[1]==a[1] and b[3]==a[3])]
            if J and z[i]: z[i]=0; z[int(rng.choice(J))]=1
        f=np.array([f2[i] if z[i] and f2[i]>0 else 10. if z[i] else 0. for i in range(len(z))])
        try: r=nlp(cm,f,z,1,int(rng.integers(10**6)),tl=5.)
        except Exception: continue
        g=r and good(r[1],z)
        if not g or g[0]<float(os.environ.get('LOW','6000')): continue
        v2,f2,z2=g
        if v2>float(os.environ.get('GOOD',.95*max(p[0] for p in P))) and len(P)<400: P.append(g)
    T=sum(z2); an=answers(cm,f2,z2); sup={(a[1],a[3],a[2]) for i,a in enumerate(cm.arcs) if z2[i]}; Y={(a[2],a[3]) for i,a in enumerate(cm.arcs) if z2[i] and a[2] in cm.B}; ans=lambda q:str(int(q[1:] in sup)) if q[0]=='Z' else an(q)
    u=1-10**-rng.uniform(.3,2.); A=[(q,ans(q)) for q in al if rng.random()<u]; vv={}
    for q in range(len(Q)):
        lo_,hi_=min(Q[q][0]),max(Q[q][0])
        for b in cm.B:
            if rng.random()<.35: vv[q,b]=sorted({round(float(w),6) for w in rng.uniform(lo_+.01,hi_-.01,int(rng.integers(1,4))) if abs(w-lim[q])>1e-3})
    vv={a:b for a,b in vv.items() if b}; cut=v2+20. if up else v2-float(rng.choice([.01,.01,.5,3.])); wrong=lambda L:[(a,i,c) for a,i,c in L if (int(z2[i]) if a=='z' else int(tuple(i) in Y))!=c]
    fx=[]
    if rng.random()<.5:
        fx,b,G=probe.probe(cm,[T,T],A,cut); w=wrong(fx); np_+=len(fx); pn+=1
        if (w or b<v2-1e-4) and not up: bad+=1; print('WRONG probe',T,v2,b,w[:5],flush=True); continue
    base,q,g,mo,nl=probe.askq(cm,[T,T],A,D,vv,fx,cut,float(os.environ.get('LIM','20'))); w=wrong(mo); ne+=len(mo); sides+=bool(mo); S.append(base-v2); k+=1; vs.add(round(v2,3)); T_[T]=T_.get(T,0)+1
    if w or base<v2-1e-4: bad+=1; up or print('WRONG askq',T,v2,base,w[:5],flush=True)
    if q:
        nq+=1; c=int(ans(q))
        if g[c]<round(v2,1)-.11 and g[c]<base-.1: bad+=1; up or print('WRONG side',q,g,v2,base,flush=True)
print('CHECK askq2 mpbp_%s%s: parts %d, different true plans %d'%(n,' (target 20 above the value)' if up else '',k,len(vs)),'values %.1f to %.1f'%(min(vs),max(vs)),'| exclusions compared: askq %d in %d parts, probe %d in %d parts'%(ne,sides,np_,pn),'| questions',nq,'| bound minus true value: smallest %.4f, median %.1f'%(min(S),float(np.median(S))),'| transfers',dict(sorted(T_.items())),'| wrong',bad,flush=True)
