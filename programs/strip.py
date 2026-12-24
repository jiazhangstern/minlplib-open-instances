"""Chimera C_m upper bounds: Lagrangian decomposition into overlapping vertical strips of w columns.  Every coupling/field is split over the strips containing it (integer parts summing exactly to
SC*original), so SC*E_min >= sum of strip minima for ANY split.  Strip minima are exact integer DPs.  Split improved by projected subgradient; strips' configurations + local search give primal points."""
import ctypes, numpy as np, sys, time, os; from concurrent.futures import ThreadPoolExecutor; from fractions import Fraction as Fr
L=ctypes.CDLL('./libchstrip.so'); L.strip_solve.restype=ctypes.c_int64
def load(fn,m):
    a=dict(C=np.zeros((m,m,4,4),np.int64),V=np.zeros((m,m,4),np.int64),H=np.zeros((m,m,4),np.int64),F=np.zeros((m,m,2,4),np.int64))
    for l in open(fn).read().split('\n')[1:]:
        s=l.split()
        if s: a[s[0]][tuple(map(int,s[1:-1]))]=int(s[-1])
    return a
def energy(a,s): V_,H_=s[:,:,0].astype(np.int64),s[:,:,1].astype(np.int64); return int((a['C']*V_[:,:,:,None]*H_[:,:,None,:]).sum()+(a['V'][:-1]*V_[:-1]*V_[1:]).sum()+(a['H'][:,:-1]*H_[:,:-1]*H_[:,1:]).sum()+(a['F']*s).sum())
def descend(a,s,rng,sweeps=30):       # block local search: alternate exact chain optimisation of all V-spins given H and of all H-spins given V
    m=len(s); s=s.astype(np.int64).copy(); e=energy(a,s)
    def chain(g,J):                    # g,J arrays [len,...]; minimise sum g s + sum J s s' along axis 0
        n=len(g); A=np.zeros_like(g);B=np.zeros_like(g); A[0]=g[0];B[0]=-g[0]
        for i in range(1,n): A[i]=np.minimum(A[i-1]+J[i-1],B[i-1]-J[i-1])+g[i]; B[i]=np.minimum(A[i-1]-J[i-1],B[i-1]+J[i-1])-g[i]
        o=np.zeros_like(g); o[-1]=np.where(A[-1]<=B[-1],1,-1)
        for i in range(n-2,-1,-1): q=J[i]*o[i+1]; o[i]=np.where(A[i]+q<=B[i]-q,1,-1)
        return o
    for _ in range(sweeps):
        s[:,:,0]=chain(np.einsum('rcjk,rck->rcj',a['C'],s[:,:,1])+a['F'][:,:,0],a['V']); s[:,:,1]=chain((np.einsum('rcjk,rcj->rck',a['C'],s[:,:,0])+a['F'][:,:,1]).transpose(1,0,2),a['H'].transpose(1,0,2)).transpose(1,0,2)
        f=energy(a,s)
        if f>=e: break
        e=f
    return e,s
class Dec:
    def __init__(S,a,w,starts,SC=1024,th=None,threads=5):
        S.a=a;S.m=m=len(a['C']);S.w=w;S.st=starts;S.SC=SC; assert starts[0]==0 and starts[-1]+w==m and all(y-x<=w for x,y in zip(starts,starts[1:])); S.pool=ThreadPoolExecutor(threads)
        S.cn=np.zeros(m,int); S.hn=np.zeros(m,int); [S.cn.__setitem__(slice(p,p+w),S.cn[p:p+w]+1) for p in starts]; [S.hn.__setitem__(slice(p,p+w-1),S.hn[p:p+w-1]+1) for p in starts]
        S.cov=[c for c in range(m-1) if S.hn[c]==0]; assert not S.cov or all(not a['H'][:,c].any() for c in S.cov)
        S.th=[]
        for i,p in enumerate(starts):
            t={k:np.zeros((m,w)+a[k].shape[2:]) for k in 'CVFH'}
            for k in 'CVF': t[k][:]=a[k][:,p:p+w]*SC/S.cn[p:p+w].reshape((1,w)+(1,)*(a[k].ndim-2))
            t['H'][:,:w-1]=a['H'][:,p:p+w-1]*SC/np.maximum(S.hn[p:p+w-1],1)[None,:,None]; S.th.append(t)
        if th is not None: S.th=th
        S.W=[np.empty(m<<(4*w),np.int32) for _ in range(min(threads,len(starts)))]; S.fix()
    def fix(S):                          # integer split with exact sums: last strip covering an item takes the remainder
        S.ti=[{k:np.rint(t[k]).astype(np.int64) for k in t} for t in S.th]
        for k in 'CVFH':
            tot=np.zeros_like(S.a[k]); last={}
            for i,p in enumerate(S.st):
                for c in range(S.w-(k=='H')): tot[:,p+c]+=S.ti[i][k][:,c]; last[p+c]=(i,c)
            for c,(i,j) in last.items(): S.ti[i][k][:,j]+=S.SC*S.a[k][:,c]-tot[:,c]
    def solve(S):
        import queue; q=queue.Queue(); [q.put(w) for w in S.W]
        def f(i):
            t={k:np.ascontiguousarray(v,dtype=np.int32) for k,v in S.ti[i].items()}; o=np.empty((S.m,S.w,2,4),np.int8); W=q.get(); P=lambda x:x.ctypes.data_as(ctypes.c_void_p)
            e=L.strip_solve(S.m,S.w,P(t['C']),P(t['V']),P(t['H']),P(t['F']),P(W),P(o)); q.put(W); return e,o
        r=list(S.pool.map(f,range(len(S.st)))); return sum(e for e,_ in r),[o for _,o in r]
    def grads(S,O):
        G=[]
        for o in O:
            v,h=o[:,:,0].astype(float),o[:,:,1].astype(float); g=dict(C=v[:,:,:,None]*h[:,:,None,:],F=o.astype(float),V=np.zeros_like(v),H=np.zeros_like(h)); g['V'][:-1]=v[:-1]*v[1:]; g['H'][:,:-1]=h[:,:-1]*h[:,1:]; G.append(g)
        for k in 'CVFH':
            cnt=S.hn if k=='H' else S.cn; av=np.zeros(S.a[k].shape); n=S.w-(k=='H')
            for i,p in enumerate(S.st): av[:,p:p+n]+=G[i][k][:,:n]
            av/=np.maximum(cnt,1).reshape((1,S.m)+(1,)*(av.ndim-2))
            for i,p in enumerate(S.st): G[i][k][:,:n]-=av[:,p:p+n]; G[i][k][:,n:]=0
        mask={'C':1.,'V':1.,'H':1.,'F':1.}; return G
def merge(S,O,rng):
    s=np.zeros((S.m,S.m,2,4),np.int8); ed=[0]+[ (S.st[i]+S.st[i-1]+S.w)//2 for i in range(1,len(S.st))]+[S.m]
    for i,p in enumerate(S.st): s[:,ed[i]:ed[i+1]]=O[i][:,ed[i]-p:ed[i+1]-p]
    return s
def optimise(S,target,tl,rng,best_s=None,log=True,lam0=1.,mom=.6):
    t0=time.time(); lb=-10**18; bth=None; ub=target; lam=lam0; bad=0; it=0; D=None; last=t0
    while time.time()-t0<tl:
        S.fix(); e,O=S.solve(); it+=1
        for z in (merge(S,O,rng),):
            f,s=descend(S.a,z,rng)
            if f<ub: ub=f; best_s=s.copy()
        if e>lb: 
            bad=0 if e>lb+S.SC*.02 else bad+1
            lb=e; bth=[{k:v.copy() for k,v in t.items()} for t in S.ti]
        else: bad+=1
        if bad>25: lam*=.7; bad=0; S.th=[{k:v.astype(float) for k,v in t.items()} for t in bth]; D=None
        G=S.grads(O); D=G if D is None else [{k:mom*d[k]+g[k] for k in g} for d,g in zip(D,G)]
        nn=sum((g[k]*d[k]).sum() for g,d in zip(G,D) for k in g); nd=sum((d[k]**2).sum() for d in D for k in d)
        if nd==0 or sum((g[k]**2).sum() for g in G for k in g)==0: break
        st=lam*(ub*S.SC-e)/nd
        for t,d in zip(S.th,D):
            for k in t: t[k]+=st*d[k]
        if log and time.time()-last>20: last=time.time(); print('  it %d bound %.3f (E>=) primal %d lam %.3f %.0fs'%(it,lb/S.SC,ub,lam,last-t0),flush=True)
        if lam<.003: break
    return lb,bth,ub,best_s,it
if __name__=='__main__':
    # test: strips covering a full small lattice must equal chidp / brute force
    rng=np.random.default_rng(0); bad=0
    for rep in range(30):
        w=4+rep%2; R=3; a=dict(C=rng.integers(-5,6,(R,w,4,4)),V=rng.integers(-5,6,(R,w,4)),H=rng.integers(-5,6,(R,w,4)),F=rng.integers(-5,6,(R,w,2,4))*(rep%3>0)); keep=np.zeros(R*w*8,bool); keep[rng.choice(R*w*8,16,replace=False)]=1; K=keep.reshape(R,w,2,4)
        a['C']=a['C']*K[:,:,0,:,None]*K[:,:,1,None,:]; v=K[:,:,0].copy(); v[-1]=0; v[:-1]&=K[1:,:,0]; a['V']=a['V']*v; h=K[:,:,1].copy(); h[:,-1]=0; h[:,:-1]&=K[:,1:,1]; a['H']=a['H']*h; a['F']=a['F']*K
        t={k:np.ascontiguousarray(x,dtype=np.int32) for k,x in a.items()}; o=np.empty((R,w,2,4),np.int8); W=np.empty(R<<(4*w),np.int32); P=lambda x:x.ctypes.data_as(ctypes.c_void_p); e=L.strip_solve(R,w,P(t['C']),P(t['V']),P(t['H']),P(t['F']),P(W),P(o))
        idx=np.argwhere(K); b=10**9
        X=1-2*((np.arange(1<<16)[:,None]>>np.arange(16))&1); s=np.ones((1<<16,R,w,2,4),np.int64)
        for q,(r,c,t_,k) in enumerate(idx): s[:,r,c,t_,k]=X[:,q]
        E=np.einsum('rcjk,nrcj,nrck->n',a['C'],s[:,:,:,0],s[:,:,:,1],optimize=True)+np.einsum('rck,nrck,nrck->n',a['V'][:-1],s[:,:-1,:,0],s[:,1:,:,0])+np.einsum('rck,nrck,nrck->n',a['H'][:,:-1],s[:,:,:-1,1],s[:,:,1:,1])+np.einsum('rctk,nrctk->n',a['F'],s)
        bad+=(e!=E.min()) or energy(a,o)!=e
    print('strip DP vs brute force (and traceback energy) mismatches',bad)
