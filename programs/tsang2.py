"""cost-reducing line switching for transswitch*spr/wpr models. First-order effect of toggling each line from the multipliers; candidates solved exactly by Ipopt. args: name seconds procs [start pkl]"""
import os; os.environ['OMP_NUM_THREADS']='1'
from ipo import *; import pickle,time,multiprocessing as mp,collections,sys
NM=sys.argv[1]; NBUS=int(NM.split('switch')[1][:4]); P=read(NM); B=sorted(P.int); m=P.m; cl=np.array(P.cl,float); cu=np.array(P.cu,float); lb0=np.array(P.lb,float); ub0=np.array(P.ub,float); Bs=set(B)
def vs(e): return [e[1]] if e[0]=='v' else [j for a in e[1:] if isinstance(a,(tuple,list)) for j in vs(a)]
rowsb=collections.defaultdict(list)
for k in range(m):
    if P.con[k] and P.con[k][0]!='n':
        for j in set(vs(P.con[k]))&Bs: rowsb[j].append(k)
lrow=collections.defaultdict(list)
for k in range(m):
    for j,c in (P.J[k].items() if isinstance(P.J[k],dict) else P.J[k]):
        if c and j in Bs: lrow[j].append((k,c))
S=None; sc=1e-4
def init():
    global S,na
    x,f,g=build(P); AP=np.array(pickle.load(open('runs/op/ts%d_ang.pkl'%NBUS,'rb'))); F0=min(B)-NBUS; E0=F0-NBUS; na=2*len(AP); i=AP[:,0].tolist(); j=AP[:,1].tolist(); ei=x[[E0+a for a in i]]; ej=x[[E0+a for a in j]]; fi=x[[F0+a for a in i]]; fj=x[[F0+a for a in j]]; im=fi*ej-ei*fj; re=ei*ej+fi*fj; t=np.tan(.26-1e-6); g=ca.vertcat(g,im-t*re,-im-t*re); S=ca.nlpsol('S','ipopt',dict(x=x,f=sc*f,g=g),{'print_time':0,'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.tol':1e-6,'ipopt.max_iter':400,'ipopt.max_cpu_time':200})
def run(a):
    off,x0=a; lb,ub=lb0.copy(),ub0.copy(); x0=np.array(x0,float).copy()
    for j in B: lb[j]=ub[j]=x0[j]=0. if j in off else 1.
    r=S(x0=x0,lbx=lb,ubx=ub,lbg=np.concatenate([cl,np.full(na,-1e20)]),ubg=np.concatenate([cu,np.zeros(na)])); x=np.array(r['x']).ravel(); st=S.stats()['return_status']; ok='Succ' in st or 'Accept' in st; pred={}
    if ok:
        lam=np.array(r['lam_g']).ravel(); y=x.copy()
        for b in B:
            y[b]=1.; one=[ev(P.con[k],y,P) for k in rowsb[b]]; y[b]=0.; zer=[ev(P.con[k],y,P) for k in rowsb[b]]; y[b]=x[b]; dv=sum(lam[k]*(o-z) for k,o,z in zip(rowsb[b],one,zer))+sum(lam[k]*c for k,c in lrow[b]); pred[b]=(dv if b in off else -dv)/sc
    return off,(objective(P,x) if ok else 1e18),x,pred,violation(P,x)
if __name__=='__main__' and not os.path.exists('runs/op/ts%d_ang.pkl'%NBUS):
    Pp=read(NM[:-1]+'p'); F_=min(Pp.int)-NBUS; pr=sorted({tuple(sorted(j-F_ for j in Pp.J[k])) for k in range(Pp.m) if Pp.con[k][0]=='n' and len(Pp.J[k])==2 and (abs(Pp.cl[k]+.26)<1e-9 or abs(Pp.cu[k]-.26)<1e-9)}); pickle.dump(pr,open('runs/op/ts%d_ang.pkl'%NBUS,'wb')); print('angle pairs',len(pr),pr[0],pr[-1],flush=True)
if __name__=='__main__':
    TL,np_=float(sys.argv[2]),int(sys.argv[3]); T0=time.time()
    if len(sys.argv)>4: off,x=pickle.load(open(sys.argv[4],'rb'))[:2]; off=frozenset(off)
    else: x=np.array(min([solx(P,z) for z in readsol(NM).values()],key=lambda x:objective(P,x) if violation(P,x)<1e-5 else 9e18),float); off=frozenset(j for j in B if x[j]<.5)
    pool=mp.get_context('spawn').Pool(np_,initializer=init); cur=pool.apply(run,((off,x),)); print(NM,'lines',len(B),'start cost %.4f'%cur[1],'off',len(cur[0]),'violation %.1e'%cur[4],'%.0fs'%(time.time()-T0),flush=True); bad={}; it=0; stall=0
    print('start pred',len(cur[3]),flush=True)
    def descend(cur,bad):
     it=0; stall=0
     while time.time()-T0<TL and stall<2:
         it+=1; pr=sorted((v,b) for b,v in cur[3].items() if bad.get(b,0)<it and v<-1e-3); c=[b for v,b in pr[:np_*4]]; print('  predicted savings',[round(-v,3) for v,b in pr[:6]],'candidates',len(pr),flush=True)
         if not c: break
         R=pool.map(run,[(cur[0]^{b},cur[2]) for b in c],chunksize=1); good=sorted([(r[1],c[i]) for i,r in enumerate(R) if r[1]<cur[1]-1e-3 and r[4]<1e-6]); [bad.__setitem__(c[i],it+6) for i,r in enumerate(R) if not r[1]<cur[1]-1e-3]
         if not good: stall+=1; continue
         stall=0; G=[b for v,b in good]; T_=[cur[0]^set(G[:q]) for q in sorted({len(G),max(1,len(G)*2//3),max(1,len(G)//2),max(1,len(G)//4),2 if len(G)>1 else 1})]; R2=pool.map(run,[(frozenset(o),cur[2]) for o in T_],chunksize=1); n=min([r for r in R+R2 if r[4]<1e-6],key=lambda r:r[1]); 
         cur=n; pass
     return cur
    SD=int(sys.argv[5]); g=np.random.default_rng(SD); best=descend(cur,{}); pickle.dump((best[0],best[2],best[1]),open('runs/op/%s_tsang%d.pkl'%(NM,SD),'wb')); print('first descent %.4f'%best[1],flush=True); rd=0
    while time.time()-T0<TL:
        rd+=1; pr=sorted((v,b) for b,v in best[3].items()); q=int(g.integers(2,7)); near=[b for v,b in pr[:120]]; offl=sorted(best[0]); pick=set(g.choice(near,q,replace=False).tolist())
        if g.random()<.6: pick|=set(g.choice(offl,min(len(offl),int(g.integers(1,5))),replace=False).tolist())
        r=pool.apply(run,((best[0]^frozenset(pick),best[2]),))
        if r[1]>1e17 or r[4]>1e-6: print('  round',rd,'perturbed point not solved',flush=True); continue
        c=descend(r,{}); print('round',rd,'toggled',len(pick),'%.3f ->'%r[1],'%.4f'%c[1],'best %.4f'%min(best[1],c[1]),'off',len(c[0]),'%.0fs'%(time.time()-T0),flush=True)
        if c[1]<best[1]-1e-3: best=c; pickle.dump((best[0],best[2],best[1]),open('runs/op/%s_tsang%d.pkl'%(NM,SD),'wb'))
    print('END best %.6f'%best[1],'off',len(best[0]),'violation %.2e'%best[4])
