"""start rows for tp3i.py (degree 44): saved rows, the (nearly) violated spots of the stored solutions, and a net over the tight region where no row is near; thinned to at most LIM rows.   python start44i.py LAST.npz ALL.npz OUT.npz LIM(multiple of the unknowns)"""
import sys,time; sys.path[:0]=['work','.']; import numpy as np, tp3i as T; from scipy.spatial import cKDTree
t0=time.time(); md=T.Md(200,110,44); z=np.load(sys.argv[1]); W=z['W']; y=z['y']; q=int(z['q']); X=np.load(sys.argv[2])['X']; lim=int(float(sys.argv[4])*md.n); old=W[q:][np.argsort(-y[q:],kind='stable')]; NW=W[:q]
xa=X[0]
for x in X[1:]: xa=.5*(xa+x)
N1=[]; N2=[]; evs=[T.Ev(md,x) for x in list(X)+[xa]]
for i,ev in enumerate(evs):
    P,v,_,_=T.minima(ev,1.1,500+i,T.NEAR); P,v=T.refine(ev,P[:7000],1.1); N1.append(P[v<-1e-6]); N2.append(P[(v>=-1e-6)&(v<T.NEAR)])
g=T.samp(2.2,1.,77,.8,1.15); m=np.min([T.slack(ev,g) for ev in evs],0); g=g[m<1e-3]
bad=T.tri(np.vstack(N1)); mild=T.tri(np.vstack(N2)); net=T.tri(g); print('violated',len(bad),'nearly',len(mild),'tight net points',len(net),'old',len(old),'%.0fs'%(time.time()-t0),flush=True)
bad=bad[T.thin(T.place(200,bad),np.arange(len(bad)),0,.15)]; net=net[cKDTree(T.place(200,np.vstack([NW,bad,old]))).query(T.place(200,net))[0]>1.5]; print('violated, thinned',len(bad),'net points with no row within 1.5 degrees',len(net))
A=np.vstack([NW,bad,net,old,mild]); E=T.place(200,A); o=np.arange(len(A)); c=np.cumsum([0,q,len(bad),len(net),len(old),len(mild)])
for d in (.2,.25,.3,.35,.4,.45,.5,.55,.6,.7):
    k=np.sort(T.thin(E,o,q,d)); print('thinned at',d,len(k),'%.2f n'%(len(k)/md.n),'kept of near/violated/net/old/nearly',np.histogram(k,c)[0],flush=True)
    if len(k)<=lim: break
np.savez(sys.argv[3],W=A[k],q=q); print('saved %.0fs'%(time.time()-t0))
