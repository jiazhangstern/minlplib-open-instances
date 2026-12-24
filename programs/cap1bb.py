"""cap1bb.py name copies(comma, first=main) workers seconds : branch and bound on the installation binaries using one network copy (a relaxation);
leaves still below the threshold get range tightening, then the other copies in turn"""
from cap1 import *; import cap1, multiprocessing as mp
def _ini(nm,c): global S_1; S_1=make(nm,c)
def _j(fx): return S_1.solve(fx)[:3]
if __name__=='__main__':
    nm=sys.argv[1]; cs=list(map(int,sys.argv[2].split(','))); NW=int(sys.argv[3]); TL=float(sys.argv[4]); P,X,UB=full(nm); thr=UB*(1-9e-5); t0=time.time(); s=make(nm,cs[0]); B=s.bin; name=lambda fx:[s.P.vn[s.y[i]] for i in fx if fx[i]>.5]; pool=mp.get_context('fork').Pool(NW,_ini,(nm,cs[0]))
    v,x,st=s.solve(); print(nm,'copy',cs[0],'UB %.6f threshold %.6f root %.4f'%(UB,thr,v),st,flush=True); O=[({},x,v)]; leaves=[]; nd=1; low=np.inf; tp=time.time()
    while O and time.time()-t0<TL:
        J=[]
        while O and len(J)<4*NW:
            fx,x,v=O.pop(); f=[(abs(x[i]-.5),i) for i in B if i not in fx] if x is not None else [(0,i) for i in B if i not in fx]
            if not f: leaves.append((v,fx)); continue
            i=min(f)[1]; J+=[({**fx,i:a},v) for a in (0.,1.)]
        for (fx,v0),(v,x,st) in zip(J,pool.map(_j,[q[0] for q in J],chunksize=1)):
            nd+=1
            if v<thr: O.append((fx,x,max(v,v0)))
            else: low=min(low,v)
        if time.time()-tp>20: tp=time.time(); print('  nodes',nd,'open',len(O),'leaves below',len(leaves),'%.0fs'%(tp-t0),flush=True)
    pool.close(); print('installation search: nodes',nd,'open',len(O),'leaves below threshold',len(leaves),'smallest pruned value %.4f'%low,'%.0fs'%(time.time()-t0),flush=True); leaves.sort(key=lambda q:q[0]); left=[]
    for v,fx in leaves:
        on=set(name(fx)); best=v; how=[]
        for c in cs:
            q=make(nm,c); q.setup(on); w,r=tighten(q,UB*(1+1e-7),6,NW,60,thr,log=False,edges=lines(q)); best=max(best,w); how.append((c,round(float(w),4),r))
            if best>=thr: break
        low=min(low,best); print('  leaf',sorted(on),'relaxed %.4f'%v,'->',how,'ok' if best>=thr else 'STILL OPEN','%.0fs'%(time.time()-t0),flush=True)
        if best<thr: left.append((best,sorted(on)))
        if time.time()-t0>TL: print('time limit'); left.append((-1,'time')); break
    print('certificate failures in the main process',getattr(s,'badcert',0)); print('RESULT',nm,'PROVED' if not O and not left else 'OPEN','bound %.6f'%min(low,UB),'gap %.2e'%((UB-min(low,UB))/UB),'nodes',nd,'left',left[:5],'%.0fs'%(time.time()-t0),flush=True)
