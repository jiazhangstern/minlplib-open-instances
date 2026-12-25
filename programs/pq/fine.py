"""pq/fine.py file link nt nth : smallest eigenvalue of one link of the stored value functions on a grid much finer than the one used to build them; lists the lowest local minima and the size of the matrices"""
import sys; sys.path.insert(0,'pq'); from cover import *
f,st,nt,nth=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); d=pickle.load(open(f,'rb')); p=Pop(d['NE'],5); p.B=d['B']; p.n=p.B.shape[1]
G=np.unique(np.r_[np.linspace(0,.5,nt),np.linspace(.5,.98,nt),np.linspace(.98,1,nt//5)]); TH=np.linspace(0,1,nth if st>1 else 1)
E=np.empty((len(G),len(TH))); nm=0.
for i in range(0,len(G),max(1,200//len(TH))):
    g=G[i:i+max(1,200//len(TH))]; C=Cen(p,d['v'],1e3); C.add(st,[(float(a),float(b)) for a in g for b in TH]); Q,t=C.unpack(d['y']); L=C.Ls(st,Q,0.); L=.5*(L+T_(L)); w=np.linalg.eigvalsh(L); E[i:i+len(g)]=w[:,0].reshape(len(g),-1); nm=max(nm,abs(w[:,-1]).max()); p.mp.clear()
m=E.min(1); lo=[k for k in range(len(G)) if m[k]<=m[max(0,k-1)] and m[k]<=m[min(len(G)-1,k+1)]]; lo.sort(key=lambda k:m[k])
print('link',st,'grid',E.size,'min %.2e'%E.min(),'below 0: %d'%(E<0).sum(),'below margin: %d'%(E<t).sum(),'largest eigenvalue %.1e'%nm,'| lowest minima',[(round(float(G[k]),5),round(float(TH[E[k].argmin()]),3),float('%.1e'%m[k])) for k in lo[:5]],flush=True)
