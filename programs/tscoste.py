"""cost-reducing line switching for transswitch*spr/wpr models. First-order effect of toggling each line from the multipliers; candidates solved exactly by Ipopt. args: name seconds procs [start pkl]"""
import os; os.environ['OMP_NUM_THREADS']='1'
from ipo import *; import pickle,time,multiprocessing as mp,collections,sys
NM=sys.argv[1]; P=read(NM); B=sorted(P.int); m=P.m; cl=np.array(P.cl,float); cu=np.array(P.cu,float); lb0=np.array(P.lb,float); ub0=np.array(P.ub,float); Bs=set(B)
def vs(e): return [e[1]] if e[0]=='v' else [j for a in e[1:] if isinstance(a,(tuple,list)) for j in vs(a)]
rowsb=collections.defaultdict(list)
for k in range(m):
    if P.con[k] and P.con[k][0]!='n':
        for j in set(vs(P.con[k]))&Bs: rowsb[j].append(k)
lrow=collections.defaultdict(list)
for k in range(m):
    for j,c in (P.J[k].items() if isinstance(P.J[k],dict) else P.J[k]):
        if c and j in Bs: lrow[j].append((k,c))
S=None; sc=1e-4; PEN=1e3; Q=[k for k in range(m) if P.con[k] and P.con[k][0]!='n' and cu[k]<1e19 and cl[k]<-1e19]; nq=len(Q)
def init():
    global S
    x,f,g=build(P); s_=ca.SX.sym('s',nq); E=ca.SX(m,1); E[Q]=s_; S=ca.nlpsol('S','ipopt',dict(x=ca.vertcat(x,s_),f=sc*f+PEN*ca.sum1(s_),g=g-E),{'print_time':0,'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.tol':1e-6,'ipopt.max_iter':400,'ipopt.max_cpu_time':200})
def run(a):
    off,x0=a; lb,ub=lb0.copy(),ub0.copy(); x0=np.array(x0,float).copy()
    for j in B: lb[j]=ub[j]=x0[j]=0. if j in off else 1.
    r=S(x0=np.concatenate([x0,np.full(nq,1e-4)]),lbx=np.concatenate([lb,np.zeros(nq)]),ubx=np.concatenate([ub,np.full(nq,1e9)]),lbg=cl,ubg=cu); X_=np.array(r['x']).ravel(); x=X_[:P.n]; sl=np.maximum(X_[P.n:],0).sum(); st=S.stats()['return_status']; ok='Succ' in st or 'Accept' in st; pred={}
    if ok:
        lam=np.array(r['lam_g']).ravel(); y=x.copy()
        for b in B:
            y[b]=1.; one=[ev(P.con[k],y,P) for k in rowsb[b]]; y[b]=0.; zer=[ev(P.con[k],y,P) for k in rowsb[b]]; y[b]=x[b]; dv=sum(lam[k]*(o-z) for k,o,z in zip(rowsb[b],one,zer))+sum(lam[k]*c for k,c in lrow[b]); pred[b]=(dv if b in off else -dv)/sc
    return off,(objective(P,x)+PEN/sc*max(sl-1e-9*0,0) if ok else 1e18),x,pred,violation(P,x)
if __name__=='__main__':
    TL,np_=float(sys.argv[2]),int(sys.argv[3]); T0=time.time()
    if len(sys.argv)>4: off,x=pickle.load(open(sys.argv[4],'rb'))[:2]; off=frozenset(off)
    else: x=np.array(min([solx(P,z) for z in readsol(NM).values()],key=lambda x:objective(P,x) if violation(P,x)<1e-5 else 9e18),float); off=frozenset(j for j in B if x[j]<.5)
    pool=mp.get_context('spawn').Pool(np_,initializer=init); cur=pool.apply(run,((off,x),)); print(NM,'lines',len(B),'start cost %.4f'%cur[1],'off',len(cur[0]),'violation %.1e'%cur[4],'%.0fs'%(time.time()-T0),flush=True); bad={}; it=0; stall=0
    while time.time()-T0<TL and stall<4:
        it+=1; pr=sorted((v,b) for b,v in cur[3].items() if bad.get(b,0)<it and v<-1e-3); c=[b for v,b in pr[:np_*4]]; print('  predicted savings',[round(-v,3) for v,b in pr[:6]],'candidates',len(pr),flush=True)
        if not c: print('no candidate left'); break
        R=pool.map(run,[(cur[0]^{b},cur[2]) for b in c],chunksize=1); good=sorted([(r[1],c[i]) for i,r in enumerate(R) if r[1]<cur[1]-1e-3 and r[4]<1e-2]); [bad.__setitem__(c[i],it+6) for i,r in enumerate(R) if not r[1]<cur[1]-1e-3]
        if not good: stall+=1; continue
        stall=0; G=[b for v,b in good]; T_=[cur[0]^set(G[:q]) for q in sorted({len(G),max(1,len(G)*2//3),max(1,len(G)//2),max(1,len(G)//4),2 if len(G)>1 else 1})]; R2=pool.map(run,[(frozenset(o),cur[2]) for o in T_],chunksize=1); n=min([r for r in R+R2 if r[4]<1e-2],key=lambda r:r[1]); 
        cur=n; print('step',it,'cost %.4f'%cur[1],'off',len(cur[0]),'violation %.1e'%cur[4],'single best saving %.3f'%(0 if not good else cur[1]-good[0][0]),'%.0fs'%(time.time()-T0),flush=True); pickle.dump((cur[0],cur[2],cur[1]),open('runs/op/%s_tse.pkl'%NM,'wb'))
    print('END cost %.6f'%cur[1],'off',len(cur[0]),'violation %.2e'%cur[4])
