"""run.py T state.json procs seconds : branch and bound with target T over the classes 'shot off is switched off', off in {0,1,4,5} (off=2,3,7,6 are the same after exchanging two centres; at most 7 of the 8 shots may be used).
State: open cells and proved leaves (cells only; the checker recomputes the bound of every leaf).  A stopped run continues; a run with a higher T reopens the leaves below it."""
import sys,json,heapq; from bb import *; from multiprocessing import get_context
def enc(C): return [[lo.tolist(),hi.tolist()] for lo,hi in C]
def dec(C): return [(np.array(a),np.array(b)) for a,b in C]
def work(a):
    """a small subtree : up to nmax nodes depth first; returns leaves and what is still open"""
    off,C,T,nmax=a; S=[(dec(C),())]; leaf=[]; n=0; t0=time.time(); mxv=[]
    while S and n<nmax and time.time()-t0<60:
        cells,c0=S.pop()
        tc=tight(cells,off)
        if tc is None: leaf.append((off,enc(cells),None)); continue
        b,ob,cols,it,_=node(tc,off,T,c0,tiny=1e-4); n+=1
        if b>T: leaf.append((off,enc(cells),b)); continue
        if ob>T and b<ob-.02: mxv.append((b,ob))
        k,x,y=split(tc,cols,off); d_=int(np.argmax(x[1]<tc[k][1])); m_=x[1][d_]; x,y=(cells[k][0].copy(),cells[k][1].copy()),(cells[k][0].copy(),cells[k][1].copy()); x[1][d_]=m_; y[0][d_]=m_; cc=[(k_,m,p) for k_,m,p,w in cols if w>1e-9]
        for q in (y,x): d=list(cells); d[k]=q; S.append((d,cc))
    return leaf,[(off,enc(c)) for c,_ in S],n,time.time()-t0,min([min(hi-lo) if 0 else max(hi-lo) for c,_ in S for lo,hi in c] or [9])
def save(sf,D): json.dump(D,open(sf+'.tmp','w')); os.replace(sf+'.tmp',sf)
def vol(o,C): return float(np.prod([np.prod((np.array(b)-a)/(HI-LO)) for k,(a,b) in enumerate(C)]))
if __name__=='__main__':
    T,sf,n,TL=float(sys.argv[1]),sys.argv[2],int(sys.argv[3]),float(sys.argv[4]); t0=ts=tp=time.time()
    D=json.load(open(sf)) if os.path.exists(sf) else dict(T=T,open=[(o,enc([(LO,HI)]*6)) for o in (1,0,4,5)],leaf=[],nodes=0,cpu=0.)
    if T>D['T']: D['open']+=[l[:2] for l in D['leaf'] if l[2] is not None and l[2]<=T]; D['leaf']=[l for l in D['leaf'] if l[2] is None or l[2]>T]
    assert T>=D['T']; D['T']=T; O=D['open']; run={}; 
    with get_context('spawn').Pool(n) as W:
        while (O or run) and time.time()-t0<TL:
            while O and len(run)<n+1: x=O.pop(); run[W.apply_async(work,((x[0],x[1],T,25),))]=x
            r=next((r for r in run if r.ready()),None)
            if r is None: time.sleep(.02); continue
            x=run.pop(r); lf,op,k,s,_=r.get(); D['leaf']+=lf; O+=op; D['nodes']+=k; D['cpu']+=s
            if time.time()-ts>120: ts=time.time(); D['open']=O+list(run.values()); save(sf,D); D['open']=O
            if time.time()-tp>20: tp=time.time(); print('T',T,'nodes',D['nodes'],'leaves',len(D['leaf']),'open',len(O),'volume open',{o:'%.3g'%sum(vol(*z) for z in O if z[0]==o) for o in (1,0,4,5)},'cpu %.0f'%D['cpu'],'%.0fs'%(time.time()-t0),flush=True)
        D['open']=O+list(run.values()); save(sf,D); W.terminate()
    print('END T',T,'nodes',D['nodes'],'leaves',len(D['leaf']),'open',len(D['open']),'cpu %.0f'%D['cpu'],'PROVED penalty >= %r'%T if not D['open'] else 'not complete','%.0fs'%(time.time()-t0))
