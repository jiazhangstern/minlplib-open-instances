"""Rounds of cuts at the root, made in parallel; all cuts in the form of condcut.py with their certificates.
cutroot.py INST CUT OUT SECONDS WORKERS [START]        START: file of an earlier run to go on from.   environment DATA: folder with rng_, rowuse_, ub_y_, ub_t_ files; LMS, LMP: cells"""
import multiprocessing as mp; import cutpool; from cutpool import *; from condcut import CondSep
def init(b):
    global CS; D=cutlib.load(b); C=cutlib.Cutter(D,json.load(open(HERE+'ub_y_%s.json'%b)),4); CS=CondSep(D,C)
def job(a):
    x,l,sub,LM=a; t=time.time(); c=CS.sep(x,l,(),LM,.005,.005,sub=sub); return c,time.time()-t
def slimcert(c): return {k:c[k] for k in ('k','v','d','l','act','al','be','cells','cond','used')}
if __name__=='__main__':
    b,CUT,out,TL,nw=sys.argv[1],float(sys.argv[2]),sys.argv[3],float(sys.argv[4]),int(sys.argv[5]); LMS=int(os.environ.get('LMS','6')); LMP=int(os.environ.get('LMP','6')); pp=cutpool.Pool(b,CUT,4)
    if len(sys.argv)>6: q=pickle.load(open(sys.argv[6],'rb')); pp.cuts=q['cuts']; pp.base=q['base']
    W=BB(addcuts(pp.P0,[(c['k'],c['v'],c['d']) for c in pp.cuts],()),'at'); W.CUT=inf; W.H.setOptionValue('objective_bound',inf); cu=[(-1,2,W.nw+j,0.,0) for j in pp.base]; W.add(cu); v=W.run(); t0=time.time(); H=[v]; ts=tl=0.; last=0; seen={}
    with mp.Pool(nw,initializer=init,initargs=(b,)) as po:
        while time.time()-t0<TL:
            x=np.array(W.H.getSolution().col_value); t1=time.time(); v,cu,x=W.separate(v,cu,x,viol=.02,most=150,rounds=20,least=.05); g=pp.full(W,x); t2=time.time(); J=[(g,l,(t,),LMS) for l,t in pp.C.X if np.maximum(g[pp.C.ix[l,t][0]],0).sum()>1e-2]+[(g,l,None,LMP) for l in range(W.nL)]; new=[c for c,t in po.imap_unordered(job,J[::-1],chunksize=1) if c is not None and c['vio']>.005]; ts+=time.time()-t2
            if not new: print('no violated cut'); break
            k0=len(pp.cuts); pp.cuts+=[slimcert(c) for c in new]; TT=addcuts(pp.P0,[(c['k'],c['v'],c['d']) for c in new])['cpool']; W.setpool(W.cp+TT); add=[(-1,2,W.nw+k0+j,0.,0) for j in range(len(new))]; W.add(add); cu+=add; v=W.run(); H.append(v); B=W.getb(); cu,B=W.purge(cu,B)
            if len(H)%3==0: W.cutdown(W.m0); W.add(cu); W.setb(B); v=W.run()
            else: W.cutdown(W.m0); W.add(cu); W.setb(B)
            tl=time.time()-t0-ts; pp.base=sorted(c[2]-W.nw for c in cu if c[2]>=W.nw)
            if time.time()-last>60: last=time.time(); print('  %.0fs round %d cuts %d in the LP %d bound %.2f  separation %.0fs LP %.0fs'%(time.time()-t0,len(H)-1,len(pp.cuts),len(pp.base),v,ts,tl),flush=True)
            if len(H)%10==0: cutpool.save(pp,out)
            if len(H)>12 and H[-1]-H[-11]<float(os.environ.get('LEAST','2')): break
    # only the cuts that were ever tight late stay: the ones in the LP and the last rounds
    cutpool.save(pp,out); print(b,'root bound %.2f'%v,'rounds',len(H)-1,'cuts',len(pp.cuts),'tight',len(pp.base),'%.0fs'%(time.time()-t0),flush=True)
