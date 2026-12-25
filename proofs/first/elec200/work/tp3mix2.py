"""best weighted average of the solutions of many rounds, second version: points are screened on the graphics processor, only points where some round is (nearly) violated are kept (elsewhere the average is satisfied too).
python tp3mix2.py N dL d3 STEP LOOPS OUT.npz files...    files: *_all.npz with X (rounds), or *_bad.npz with P (extra points a,b,phi); solutions of a lower degree are embedded.   Sampled check only; the proof is tp3check.py"""
import sys,time; sys.path[:0]=['work','.']; import numpy as np, tp3b as T; from gslack import GEv; from scipy.optimize import linprog; from tp3g import ring
N,dL,d3=map(int,sys.argv[1:4]); hs=float(sys.argv[4]); loops=int(sys.argv[5]); out=sys.argv[6]; EN={72:2255.001190975,200:18438.842717530406}; t0=time.time(); md=T.Md(N,dL,d3)
def embed(x,dl,d):
    if (dl,d)==(dL,d3): return x
    m=T.Md(N,dl,d); assert dl<=dL and d<=d3; F=[np.zeros((q,q)) for q in md.sz]
    for k,f in enumerate(m.mats(x)): F[k][:len(f),:len(f)]=f
    y=np.zeros(md.n); y[:dl+1]=x[:dl+1]; y[md.off[0]:]=md.vec(F); return y
X=[]; PX=[]
for f in sys.argv[7:]:
    z=np.load(f)
    if 'P' in z: PX.append(z['P']); continue
    q=f.split('/')[-1].split('_'); L=z['X'] if 'X' in z else z['x'][None]; X+=[embed(x,int(q[2]),int(q[3])) for x in L]
X=np.array(X); val=X@md.c; K=len(X); print('solutions',K,'values',val.round(3),flush=True); T.FINE=.45
# solutions with a value far above the rest of the late ones only harm when violated a lot; all are offered to the linear program
G=[GEv(md,x) for x in X]; E=[T.Ev(md,x) for x in X]; P=[]; mins=np.zeros(K)
def scan(ev,h,seed,cut,cap=4000):          # local minima of the slack below cut, refined in double precision
    p=np.vstack([T.samp(h,.5,seed,T.FINE),ring(N,.7*h,seed)]); v=ev(p); k=np.where(v<cut+3e-6)[0]; p=p[k]; v=v[k]; return p,v,float(v.min()) if len(v) else 1.
P0=np.vstack([T.samp(hs,.5,100,.45),ring(N,.7*hs,100)]); V=np.stack([g(P0) for g in G],1); mins=V.min(0); keep=V.min(1)<3e-6; P=P0[keep]; S=V[keep].astype(float); print('sample',len(P0),'kept',len(P),'worst of each',mins.round(5),'%.0fs'%(time.time()-t0),flush=True); del V,P0
def add(p):
    global P,S; P=np.vstack([P,p]); S=np.vstack([S,np.stack([T.slack(e,p) for e in E],1)])
if PX: add(np.vstack(PX))
class Mix:         # refine() needs only values
    def __init__(s,x): s.e=T.Ev(md,x); s.g=GEv(md,x)
for q in range(loops):
    act=np.unique(np.r_[np.argsort(S.min(1))[:3000],np.arange(max(0,len(S)-6000),len(S))])
    for it in range(60):
        r=linprog(-val/EN[N],A_ub=np.vstack([1-S[act],np.ones(K)]),b_ub=np.r_[np.full(len(act),1-1e-7),1.],bounds=(0,None),method='highs'); l=r.x; g=S@l+1-l.sum(); bad=np.where(g<5e-8)[0]
        if not len(bad): break
        act=np.union1d(act,bad[np.argsort(g[bad])[:3000]])
    x=l@X; m=Mix(x); h=hs*(1,.83,.71,.9)[q%4]; p,v,_=scan(m.g,h,200+q,1e-5); H=np.radians(h); C=np.floor(np.stack([p[:,0]/H,p[:,1]/H,p[:,2]*np.maximum(np.maximum(np.sin(p[:,0]),np.sin(p[:,1])),.2)/H],1)/1.5).astype(int); o=np.argsort(v); _,i=np.unique(C[o],axis=0,return_index=True); p=p[o[np.sort(i)[:6000]]]   # best point of every cell
    ms=0.; nb=0
    if len(p):
        p,v=T.refine(m.e,p,h,6); ms=v.min(); b=v<5e-8; nb=b.sum(); b_=md.c@x
    b_=md.c@x; print('loop',q,'weights',{int(i):round(float(w),3) for i,w in enumerate(l) if w>1e-4},'sum %.7f'%l.sum(),'value %.5f'%b_,'cells',len(p),'violated',nb,'worst %.2e'%ms,'valid on grid %.5f'%(b_/(1+max(0,-ms))),'gap %.3e'%(1-b_/(1+max(0,-ms))/EN[N]),'%.0fs'%(time.time()-t0),flush=True); np.savez(out,x=x,l=l,val=b_,ms=ms,P=p[:nb] if len(p) else p)
    if ms>-2e-7: break
    add(p[v<5e-7])
