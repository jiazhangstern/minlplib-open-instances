from bbc import *; import treec2
b,CUT=os.environ['INST'],float(os.environ['CUT']); W=treec2.make(b,CUT); W.B0=W.getb(); T={}
def tm(name,f):
    def g(*a,**k): t=time.time(); r=f(*a,**k); T.setdefault(name,[0,0.]); T[name][0]+=1; T[name][1]+=time.time()-t; return r
    return g
W.newcuts=tm('newcuts',W.newcuts); W.separate=tm('separate',W.separate); W.branch2=tm('branch',W.branch2); RUN=W.run; W.run=lambda *a: tm('trial LPs' if a and a[0]<1000 else 'full LPs',RUN)(*a); MB=W.pp.P0['M'].shape[0]; RU=np.zeros(MB); NR=[0]
def runc(*a,RR=W.run):
    v=RR(*a)
    if not a:
        y=np.array(W.H.getSolution().row_dual)
        if len(y)>=MB: RU[:]+=abs(y[:MB])>1e-7; NR[0]+=1
    return v
W.run=runc; W.index=tm('index',W.index); treec2.W=W; t=time.time(); r=treec2.work((0,[],float(sys.argv[1]),1e9,[])); print('nodes',r[2],'%.1fs'%(time.time()-t),{k:(v[0],round(v[1],1)) for k,v in T.items()},'LP its',W.it,'LPs',W.nlp,'cut its',W.CS.nit,'cut LPs',W.CS.ns,'rows in the LP',W.m0,len(W.recent))

if 'ROWUSE' in os.environ: np.savez(os.environ['ROWUSE'],U=RU,n=NR[0]); print('rows',MB,'with a price in at least 0.5%% of %d LPs: %d'%(NR[0],(RU>=.005*NR[0]).sum()),'ever',(RU>0).sum())
