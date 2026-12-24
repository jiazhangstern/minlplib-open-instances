"""swbb.py name soc|sdp seconds workers : prove a transmission-switching model infeasible by branching on switches near the failing buses.
A node is closed only by a Farkas certificate whose margin, recomputed by check2 from the raw rows, is positive."""
import sys,time,copy,collections; from pf2 import *; from wno import rowvars
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
nm,mode,TL,NW=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]); K=None
def setup():
    global K,order,P
    P=read(nm); K=canon2(P); (sdp(K) if mode=='sdp' else soc(K)); RT=os.environ.get('ROOT'); x=np.zeros(P.n) if RT else np.load('runs/grid_%s.npy'%nm); Z=set(P.int); root=[]
    rows=[rowvars(P,k) for k in range(P.m)]; own=collections.defaultdict(set)
    for k in range(P.m):
        z=rows[k]&Z
        if z: [own[j].update(z) for j in rows[k]-Z]
    for k in range(P.m):
        if (not P.con[k] or P.con[k][0]=='n') and P.cl[k]==P.cu[k]:
            c0=float(P.con[k][1]) if P.con[k] else 0.; v=c0+sum(float(c)*x[j] for j,c in P.J[k].items())-P.cl[k]
            if (P.cn[k] in RT.split(',') if RT else abs(v)>1e-6) and len(rows[k])>1: root+=[z for j in rows[k] for z in own.get(j,())]
    adj=collections.defaultdict(set); at=collections.defaultdict(set)
    for z,(ab,_,_) in K.sw.items(): [at[b].add(z) for b in ab]
    for S in at.values(): [adj[z].update(S) for z in S]
    order=list(dict.fromkeys(root)); 
    for z in order: order+=[y for y in sorted(adj[z]) if y not in order]
def node(fx):
    k=copy.copy(K); k.lo=list(K.lo); k.hi=list(K.hi); k.L=list(K.L)
    for z,v in fx: k.lo[z]=k.hi[z]=float(v)
    try: lo,hi=tighten(k)
    except Exception as e: return fx,None,'tighten '+repr(e)[:80]
    if any(lo[v]>hi[v]+1e-9 for v in range(k.n)): lo,hi=list(k.lo),list(k.hi)          # leave the proof to the certificate
    try: st,val,y,lam,Zs,xs=relax2(k,lo,hi,feas=True,tl=120)
    except BaseException as e: return fx,None,'solver '+repr(e)[:80]
    if 'nfeasible' in st:
        m=check2(k,lo,hi,y,lam,Zs,feas=True); return fx,m,st
    return fx,None,st
if __name__=='__main__':
    setup(); print(nm,mode,'switches',len(K.sw),'first',[P.vn[z] for z in order[:12]],flush=True); t=time.time(); done=0; op=[()]; mm=1e9; odd=collections.Counter(); deep=0; reach=0
    with ProcessPoolExecutor(NW,initializer=setup) as ex:
        run_={}
        while op or run_:
            while op and len(run_)<NW: f=op.pop(); run_[ex.submit(node,f)]=f
            fin,_=wait(run_,return_when=FIRST_COMPLETED)
            for q in fin:
                f=run_.pop(q); fx,m,st=q.result(); done+=1; deep=max(deep,len(fx))
                if m is not None and m>0: mm=min(mm,m)
                else:
                    odd[st+(' margin<=0' if m is not None else '')]+=1
                    if len(fx)==len(order): reach+=1; print('LEAF NOT EXCLUDED',[(P.vn[z],v) for z,v in fx][:20],st,flush=True); continue
                    z=order[len(fx)]; op+=[fx+((z,1),),fx+((z,0),)]
            if done%50<len(fin): print('  nodes',done,'open',len(op)+len(run_),'deepest',deep,'%.0fs'%(time.time()-t),flush=True)
            if time.time()-t>TL or reach>3: print('STOPPED open',len(op)+len(run_)); [q.cancel() for q in run_]; break
        else: print('RESULT',nm,mode,'nodes',done,'open 0','not excluded',reach,'smallest margin %.3g'%mm,'deepest',deep,'INFEASIBLE' if reach==0 else '','%.0fs'%(time.time()-t))
    print(dict(odd))
