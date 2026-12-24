"""recheck of kall_circlespolygons_c1p5a: the 36 recorded width slabs again, with loosened nonlinear rows (WIDEN) and another random seed; reads the old state, writes only its own file. args: workers seconds"""
import sys,os,json,time; from multiprocessing import Pool; from polyrun import *
if __name__=='__main__':
    n,TT=int(sys.argv[1]),float(sys.argv[2]); O='runs/recheck_poly.json'; D=[tuple(a) for a in json.load(open('runs/polyrun_state.json'))['done']]; st=json.load(open(O)) if os.path.exists(O) else {}; t0=time.time()
    q=[(a,b,1500.) for a,b in sorted(D,key=lambda z:z[1]-z[0],reverse=True) if '%r,%r'%(a,b) not in st]; print('slabs',len(D),'left',len(q),'WIDEN',os.environ.get('WIDEN'),flush=True)
    with Pool(n) as p:
        run=[]
        while (q or run) and time.time()-t0<TT:
            while q and len(run)<n: a=q.pop(0); run.append(p.apply_async(job,(a,)))
            time.sleep(1)
            for h in list(run):
                if h.ready(): run.remove(h); lo,hi,TL,s_,d,nn,tt,pt=h.get(); st['%r,%r'%(lo,hi)]=[s_,d,nn,tt,pt]; json.dump(st,open(O,'w')); print('[%.4f,%.4f]'%(lo,hi),s_,'nodes',nn,'%.0fs'%tt,'left',len(q)+len(run),pt if pt else '',flush=True)
        p.terminate()
    k=[st.get('%r,%r'%a,[None])[0] for a in D]; print('RESULT',{x:k.count(x) for x in set(k)},'of',len(D),'ALL INFEASIBLE AGAIN' if k.count('infeasible')==len(D) else 'not complete',flush=True)
