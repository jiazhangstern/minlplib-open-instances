"""worker: slp2 search with a shared best file.  slp3.py SEED SECONDS SHARED.npz  (SHARED holds f,q; written atomically, so a restart continues from it)"""
from slp2 import *
def get_s(p):
    try: d=np.load(p); return float(d['f']),d['q']
    except Exception: return None
def put(p,f,q,seed):
    c=get_s(p); LOW={'b5':-60696.361190443815,'a5':-28257.76,'b0':-45466.55,'b2':-56537.37,'c0':-100125.95,'c1':-120670.,'c3':-130315.03}
    if f<min(LOW.values()) or f<LOW.get(os.path.basename(p)[:2],-1e30)-1e-3: print('REJECTED impossible value',f,flush=True); return
    if c is None or f<c[0]-1e-7: t='%s.%d.npz'%(p[:-4],seed); np.savez(t,f=f,q=q); os.replace(t,p)
if __name__=='__main__':
    seed,TL,p=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3]; rng=np.random.default_rng(seed); a=S2(); t0=time.time(); b=get_s(p); best=cur=b; k=last=0; T=[.5,1.5,4.][seed%3]; ps=np.array([.3,.3,.25,.1,.05]) 
    while time.time()-t0<TL:
        k+=1; R=set(rng.choice(a.nL,int(rng.choice([1,2,3,4,6],p=ps)),replace=False).tolist()); ns=float(rng.choice([1e-4,.01,.1])); q1,y1,v1=a.rel(cur[1],R,ns,rng); t1=time.time(); D=float(rng.choice([.05,.15,.4])); r=a.full(q1,y1,D,int(rng.choice([3,5,8])),80)
        if r[0]<cur[0]-1e-6 or rng.random()<np.exp(-(r[0]-cur[0])/T):
            if abs(r[0]-cur[0])>1e-4: last=k
            cur=(r[0],r[1])
        if r[0]<best[0]-1e-5: best=(r[0],r[1]); put(p,*best,seed); print(k,sorted(R),'rel %.2f'%(v1-LB),'loss %.4f'%(r[0]-LB),'t %.0f'%(time.time()-t0),flush=True)
        if k-last>30 or k%80==0: c=get_s(p); best=c if c[0]<best[0] else best; cur=best; last=k
        if k%100==0: print('trials',k,'cur %.3f best %.4f'%(cur[0]-LB,best[0]-LB),'t %.0f'%(time.time()-t0),flush=True)
