"""waterful2 over the whole range of the source flow s1. python wfall.py seconds workers tag [resume] : each range by wfad.solve; ranges that do not close are halved and keep their flow pieces"""
import sys,os,time,pickle,heapq,signal,io,contextlib,multiprocessing as mp; os.environ['CT']='1'; from wfad import *
FAC=float(os.environ.get('FAC','-9e-5'))
def ini(): signal.signal(signal.SIGINT,signal.SIG_IGN)
def job(a):
    s1,qr,tx,bd,TM=a; info={'split':True,'bound':bd}; f=io.StringIO(); t=time.time()
    with contextlib.redirect_stdout(f): ok,qr=solve(s1,TM,FAC,True,qr,None,tx,info)
    return s1,ok,qr,tx,info,time.time()-t
if __name__=='__main__':
    TL,NW,tag=float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; OUT='runs/w2/wfall_%s.pkl'%tag; t0=time.time(); lim=UBEST*(1+FAC); done=[]; best=1e9
    if 'resume' in sys.argv: q=pickle.load(open(OUT,'rb')); assert q['lim']==lim; T=q['T']; done=q['done']; best=q['best']
    else: ed=np.linspace(0,Q1[1],int(os.environ.get('N0','25'))+1); T=[(0.,(float(a),float(b)),{},{}) for a,b in zip(ed[:-1],ed[1:])]
    print('limit %.6f'%lim,'ranges',len(T),flush=True); TM=float(os.environ.get('TM','400')); ts=t0
    def save(run): pickle.dump(dict(lim=lim,T=T+[a for a,_ in run],done=done,best=best),open(OUT+'.tmp','wb')); os.replace(OUT+'.tmp',OUT)
    with mp.get_context('spawn').Pool(NW,ini) as pool:
        run=[]
        while (T or run) and time.time()-t0<TL:
            T.sort(key=lambda q:q[0])
            while T and len(run)<NW: a=T.pop(0); run.append((a,pool.apply_async(job,((a[1],a[2],a[3],a[0],TM),))))
            for q in [q for q in run if q[1].ready()]:
                run.remove(q); s1,ok,qr,tx,info,dt=q[1].get(); best=min(best,info.get('true',1e9)); n=sum(len(v)-1 for v in qr.values())
                if ok: done.append((s1,n)); 
                else: m=(s1[0]+s1[1])/2; T+=[(info['bound'],(s1[0],m),{k:list(v) for k,v in qr.items()},{k:list(v) for k,v in tx.items()}),(info['bound'],(m,s1[1]),{k:list(v) for k,v in qr.items()},{k:list(v) for k,v in tx.items()})]
                L=[a[0] for a in T]+[a[0][0] for a in run]; print('s1 %.5f..%.5f'%s1,'CLOSED' if ok else 'split','bound %.2f value %.2f pipe %.2f pump %.2f'%tuple(info.get(k,0) for k in ('bound','value','pipe','pump')),'rounds',info.get('rounds'),'pieces',n,'%.0fs |'%dt,'closed share %.4f'%(sum(b-a for (a,b),_ in done)/Q1[1]),'open',len(T)+len(run),'lowest %.2f'%(min(L) if L else 1e9),'best point value seen %.3f'%best,'%.0fs'%(time.time()-t0),flush=True); save(run)
            time.sleep(.02)
        save(run); pool.terminate()
    print('RESULT','CLOSED: nothing below %.6f'%lim if not T and not run else 'open %d'%(len(T)+len(run)),'%.0fs'%(time.time()-t0))
