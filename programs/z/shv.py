"""python z/shv.py name rounds workers outtag : shaving. SRC=tag of the log to continue, CUTS as in obcb.py. For each range, the outer part (share f of the width) is tested alone; if the LP on it is contradictory under the cost limit, that part is removed.
Logged as ('shv',j,side,new end,rows,multipliers) with the ranges of the tested part; z/chk.py replays it exactly."""
import signal; from obcb import *; from ipmf import ipmroot
def sini(nm): global S_; signal.signal(signal.SIGINT,signal.SIG_IGN); S_=Oc(nm,{}); S_.ST=0; S_.IT=(4000,1500)
def shave(a):
    j,sd,f,l,u,bas=a; s=S_; lo,hi=s.lo.copy(),s.hi.copy(); lo[s.bv]=l; hi[s.bv]=u; t=time.time(); w=hi[j]-lo[j]
    if sd>0: m=float(lo[j]+f*w); hi[j]=m                     # tested part: below m; if empty, m is a new lower end
    else: m=float(hi[j]-f*w); lo[j]=m
    s.vb=-INF; s.stalled=True; o=('',-INF,None,None,None,None) if os.environ.get('IPMS') else s.solve(lo,hi,bas,tl=float(os.environ.get('TLS','4'))); ok=o[0]=='Infeasible' and o[4] is not None; e=None
    yv=o[4] if ok else None
    if not ok and s.stalled: v_,yv=s.ipmcost(lo,hi); s.vb=v_; ok=yv is not None
    if ok: i=np.nonzero(yv)[0]; e=(lo[s.bv],hi[s.bv],('shv',j,sd,m,i,yv[i]))
    return j,sd,f,e,time.time()-t
if __name__=='__main__':
    nm,NR,NW,tag=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; t0=time.time(); OUT='runs/w2/cert_%s%s.pkl'%(nm,tag); C=pickle.load(open('runs/w2/cert_%s%s.pkl'%(nm,os.environ.get('SRC','').replace('-','')),'rb')); F=Oc(nm,{}); F.ST=0; F.NS=5; F.GT=1e-5; F.IT=(20000,6000); bv=F.bv; assert C['lim']==F.lim and not C['closed']; log=list(C['log']); lo,hi=F.lo.copy(),F.hi.copy(); w00=hi-lo; done=False
    for c_ in filter(None,os.environ.get('CUTS','').split(';')): *k_,sg_,v_=c_.split(','); log.append((None,None,('cut',F.m.n[(k_[0],*map(int,k_[1:]))],1 if sg_=='>' else -1,float(v_),np.zeros(0,np.int64),np.zeros(0))))
    for _,_,e in log: j=e[1]; (lo.__setitem__(j,max(lo[j],e[3])) if e[2]>0 else hi.__setitem__(j,min(hi[j],e[3])))
    def save(): pickle.dump(dict(name=nm,fac=FAC,lim=F.lim,lo0=F.lo[bv],hi0=F.hi[bv],bv=bv,log=log,closed=done),open(OUT,'wb'))
    def root():
        o=ipmroot(F,lo,hi)
        if o[0]=='Infeasible' or o[5] is None or len(o[4])!=len(F.rl)+4*F.p: o=F.solve(lo,hi,bas,tl=20.)
        return o
    fr={}; bas=None
    with mp.get_context('spawn').Pool(NW,sini,(nm,)) as pool:
        for rd in range(NR):
            o=F.solve(lo,hi,bas,tl=6.) if bas is not None else root()
            if o[0]=='Infeasible' and o[4] is not None: i=np.nonzero(o[4])[0]; log.append((lo[bv].copy(),hi[bv].copy(),('inf',-1,0,0.,i,o[4][i]))); done=True; break
            if o[0]!='Optimal': o=root()
            if o[5] is not None: bas=o[5]
            w0=(hi-lo).copy(); T=[(int(j),sd) for j in bv for sd in (1,-1) if w0[j]>1e-4*w00[j] and w0[j]>1e-7 and fr.get((int(j),sd),.5)>.04]; T.sort(key=lambda q:-fr.get(q,.5)*w0[q[0]]/w00[q[0]]); print('round',rd,'root %.4f %s'%(o[1],o[0]),'tests',len(T),'mean width %.4f'%np.mean((hi-lo)[bv]/w00[bv]),'steps',len(log),'%.0fs'%(time.time()-t0),flush=True)
            if not T: break
            it=iter(T); run=[]; more=True; n=ok=0
            while (more or run) and not done:
                while more and len(run)<NW+2:
                    q=next(it,None)
                    if q is None: more=False; break
                    if hi[q[0]]-lo[q[0]]<1e-7: continue
                    run.append(pool.apply_async(shave,((*q,fr.get(q,.5),lo[bv],hi[bv],bas),)))
                for r_ in [r_ for r_ in run if r_.ready()]:
                    run.remove(r_); j,sd,f,e,dt=r_.get(); n+=1
                    if e is None: fr[j,sd]=f*.45; continue
                    ok+=1; fr[j,sd]=min(.7,f*1.4); m=e[2][3]
                    if (sd>0 and m>=hi[j]) or (sd<0 and m<=lo[j]): log.append(e); log.append((None,None,('emp',j,sd,m,np.zeros(0,np.int64),np.zeros(0)))); done=True; break             # nothing is left of this range
                    if sd>0 and m>lo[j]: log.append(e); lo[j]=m
                    elif sd<0 and m<hi[j]: log.append(e); hi[j]=m
                time.sleep(.002)
            print('     removed',ok,'of',n,'mean width left %.3f'%np.mean((hi-lo)[bv][w0[bv]>1e-7]/w0[bv][w0[bv]>1e-7]),'%.0fs'%(time.time()-t0),flush=True); save()
            if done: break
        pool.terminate()
    save(); print('INFEASIBLE under the limit %.6f'%F.lim if done else 'RESULT open','steps',len(log),'%.0fs'%(time.time()-t0))
