import sys; sys.path[:0]=['work']; from spob import *
if __name__=='__main__':
    cut=float(sys.argv[1]); tl=float(sys.argv[2]); nw=int(sys.argv[3]); fn='work/sp_box.npz'; box=[np.ones(n),np.full(n,10.),np.full(n,-12.5),np.full(n,25.)]; t0=time.time(); bd=1377.72; u0=None
    # priority: members whose relaxed value a is above 1 or stress near a limit
    b,x,_=bound(*box); a=x[:n]; w=W@x[2*n:]; pr=np.argsort(-(a-1)*10-np.maximum(w/25,-w/12.5)); 
    ch=[list(pr[i::nw*4]) for i in range(nw*4)]
    with Pool(nw) as p:
        for rnd in range(20):
            if time.time()-t0>tl: break
            res=p.map(work,[(c,box,cut,max(5,tl/2/4)) for c in ch],chunksize=1); k=0
            for r in res:
                for e,l,u in r:
                    if l>box[2][e]+1e-4: box[2][e]=l-1e-6; k+=1
                    if u<box[3][e]-1e-4: box[3][e]=u+1e-6; k+=1
            b,x,s=bound(*box); print('round',rnd,'tightened',k,'bound',b,s,'mean width',(box[3]-box[2]).mean(),'%.0fs'%(time.time()-t0),flush=True); np.savez(fn,la=box[0],ua=box[1],lw=box[2],uw=box[3],cut=cut)
            if not k: break
