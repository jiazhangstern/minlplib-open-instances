"""greedy line-switching search for a feasible point of transswitch2383wpr (elastic slack on all limits, minimised by Ipopt)"""
import os; os.environ['OMP_NUM_THREADS']='1'
from ipo import *; import pickle,time,multiprocessing as mp,collections
P=read('transswitch2383wpr'); B=sorted(P.int); m=P.m; cl=np.array(P.cl,float); cu=np.array(P.cu,float)
def vs(e): return [e[1]] if e[0]=='v' else [j for a in e[1:] if isinstance(a,(tuple,list)) for j in vs(a)]
quad=[k for k in range(m) if P.con[k] and P.con[k][0]!='n' and cu[k]<1e19 and cl[k]<-1e19]; VL=[k for k in range(m) if abs(cl[k]-.9025)<1e-9 and P.con[k] and P.con[k][0]=='+']; e0=11544; NB=2383
ends={}; flowv={}
for k in range(m):
    if P.con[k] and P.con[k][0]!='n' and cl[k]==cu[k]==0:
        v=vs(P.con[k]); b=[j for j in v if j in P.int]
        if len(set(b))==1:
            bs={(j-e0)%NB for j in v if e0<=j<e0+2*NB}; ends.setdefault(b[0],set()).update(bs); 
            for j,c in P.J[k].items():
                if c: flowv.setdefault(b[0],set()).add(j)
bus_of={k:min(vs(P.con[k]))-e0 for k in quad if all(e0<=j<e0+2*NB for j in vs(P.con[k]))}
if __name__=='__main__': print('lines with ends',len(ends),collections.Counter(len(s) for s in ends.values()),'voltage limits',len(bus_of),'other limits',len(quad)-len(bus_of),flush=True)
adj=collections.defaultdict(set)
for b,s in ends.items():
    for i in s: adj[i].add(b)
S=None; lb0=np.array(P.lb,float); ub0=np.array(P.ub,float)
def init():
    global S
    x,f,g=build(P); s=ca.SX.sym('s',len(quad)); E=ca.SX(m,1); E[quad]=s
    S=ca.nlpsol('S','ipopt',dict(x=ca.vertcat(x,s),f=1000*ca.sum1(s)+1e-7*f,g=g-E),{'print_time':0,'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.tol':1e-8,'ipopt.max_iter':300,'ipopt.max_cpu_time':40})
def run(a):
    off,x0=a; lb,ub=lb0.copy(),ub0.copy(); x0=x0.copy()
    for j in B: lb[j]=ub[j]=x0[j]=0. if j in off else 1.
    n=len(quad); r=S(x0=np.concatenate([x0,np.full(n,.01)]),lbx=np.concatenate([lb,np.zeros(n)]),ubx=np.concatenate([ub,np.full(n,1e9)]),lbg=cl,ubg=cu); X=np.array(r['x']).ravel(); st=S.stats()['return_status']; sl=np.maximum(X[P.n:],0); return off,(sl.sum() if 'Succ' in st or 'Accept' in st else 1e9),sl,X[:P.n]
if __name__=='__main__':
    T0=time.time(); TL=float(sys.argv[1]); pool=mp.get_context('spawn').Pool(6,initializer=init); x=np.load('runs/op/ts2383_x.npy'); off=frozenset(); cur=pool.apply(run,((off,x),)); print('start',cur[1],flush=True); tried={off}
    while time.time()-T0<TL and cur[1]>1e-7:
        bad=[bus_of[quad[i]] for i in np.argsort(-cur[2]) if cur[2][i]>1e-7 and quad[i] in bus_of]; seen={}; fr=set(bad)
        for d in range(3):
            nx=set()
            for i in fr:
                for b in adj[i]:
                    if b not in seen: seen[b]=d; nx|=ends[b]
            fr=nx
        c=sorted((b for b in seen if b not in cur[0]),key=lambda b:seen[b])[:110]; jobs=[(cur[0]|{b},cur[3]) for b in c if cur[0]|{b} not in tried]+[(cur[0]-{b},cur[3]) for b in cur[0] if cur[0]-{b} not in tried]; tried|={j[0] for j in jobs}
        if not jobs: print('no move left'); break
        best=None; R=[]
        for r in pool.imap_unordered(run,jobs): R.append(r)
        R.sort(key=lambda r:r[1]); print('off',len(R[0][0]),'slack %.6f'%R[0][1],'next %.6f'%R[1][1] if len(R)>1 else '','violated',int((R[0][2]>1e-7).sum()),'line ends',[sorted(ends[b]) for b in R[0][0]][-4:],'%.0fs'%(time.time()-T0),flush=True)
        if R[0][1]>=cur[1]-1e-9: print('stuck at',cur[1]); break
        cur=R[0]; pickle.dump((cur[0],cur[3]),open('runs/op/ts2383_best.pkl','wb'))
    print('END',cur[1],sorted(cur[0])); pool.terminate()
