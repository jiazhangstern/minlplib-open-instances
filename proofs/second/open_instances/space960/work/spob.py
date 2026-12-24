"""space960: LP relaxation with general boxes + cutoff; bound tightening.  python spob.py CUTOFF SECONDS WORKERS"""
import numpy as np,sys,highspy,time; from multiprocessing import Pool
d=np.load('work/sp.npz'); W,Q,F=d['W'],d['Q'],d['F']; n=960; m=len(F); inf=highspy.kHighsInf
W=np.where(abs(W)<1e-12,0,W); nzW=[np.nonzero(W[e])[0] for e in range(n)]
def build(la,ua,lw,uw,cut=None):
    """vars a(n) f(n) u(m); w=W u substituted.  f=a*w McCormick"""
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1)
    for e in range(n): h.addVar(float(la[e]),float(ua[e]))
    for e in range(n): h.addVar(-inf,inf)
    for q in range(m): h.addVar(-15.,15.)
    for q in range(m): j=np.nonzero(Q[q])[0]; h.addRow(F[q],F[q],len(j),(n+j).astype(np.int32),Q[q,j])
    for e in range(n): j=nzW[e]; h.addRow(float(lw[e]),float(uw[e]),len(j),(2*n+j).astype(np.int32),W[e,j])
    for e in range(n):
        j=nzW[e]; ix=np.r_[e,n+e,2*n+j].astype(np.int32); L,U,l,u=float(la[e]),float(ua[e]),float(lw[e]),float(uw[e])
        for A,w,s in ((L,l,1),(U,u,1),(U,l,-1),(L,u,-1)):      # f - A w - w0 a  >= -A w0  (s=1) / <= (s=-1)
            v=np.r_[-w,1.,-A*W[e,j]]; r=-A*w; h.addRow(r if s>0 else -inf,inf if s>0 else r,len(ix),ix,v)
    if cut is not None: h.addRow(-inf,float(cut),n,np.arange(n,dtype=np.int32),np.ones(n))
    return h
def bound(la,ua,lw,uw):
    h=build(la,ua,lw,uw); h.changeColsCost(n,np.arange(n,dtype=np.int32),np.ones(n)); h.setOptionValue('solver','ipm'); h.run(); return h.getInfo().objective_function_value,np.array(h.getSolution().col_value),str(h.getModelStatus())
def work(a):
    es,box,cut,tl=a; la,ua,lw,uw=[x.copy() for x in box]; h=build(la,ua,lw,uw,cut); t0=time.time(); out=[]; Z=np.zeros(m); ju=np.arange(2*n,2*n+m,dtype=np.int32); h.setOptionValue('solver','ipm'); h.run(); h.setOptionValue('solver','simplex')
    for e in es:
        r=[]
        for sg in (1,-1):
            h.changeColsCost(m,ju,sg*W[e]); h.run(); ok=h.getModelStatus()==highspy.HighsModelStatus.kOptimal; r.append(sg*h.getInfo().objective_function_value if ok else (-inf if sg>0 else inf))
        out.append((e,r[0],r[1]))
        if time.time()-t0>tl: break
    return out
if __name__=='__main__':
    box=[np.ones(n),np.full(n,10.),np.full(n,-12.5),np.full(n,25.)]; t=time.time(); print(bound(*box)[::2],'%.1fs'%(time.time()-t),flush=True); cut=float(sys.argv[1]); t=time.time(); rng=np.random.default_rng(0); es=rng.permutation(n)[:8]; o=work((es,box,cut,30)); print(len(o),'members','%.1fs'%(time.time()-t)); print([(e,round(a,3),round(b,3)) for e,a,b in o])
