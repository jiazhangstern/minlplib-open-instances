"""pq/cover2.py start.pkl out.pkl slack seconds rounds : as cover.py, but every link is scanned on a much finer grid (one process per link), the local minima in (tau,theta) are located by local search, and all minima below a third of the margin are added as points"""
import sys; sys.path.insert(0,'pq'); from cover import *
from multiprocessing import get_context
from scipy.optimize import minimize
def evs(p,v,y,st,P):
    C=Cen(p,v,1e3); C.add(st,P); Q,_=C.unpack(y); L=C.Ls(st,Q,0.); return np.linalg.eigvalsh(.5*(L+T_(L)))[:,0]
GR=np.unique(np.r_[np.linspace(0,.5,1000),np.linspace(.5,.98,500),np.linspace(.98,1,300),1-np.logspace(-6,-2,60)])
def scan2(a):
    B,v,y,st,lim,NE=a; p=Pop(NE,5); p.B=B; p.n=B.shape[1]; TH=np.linspace(0,1,17) if st>1 else np.zeros(1); E=np.empty((len(GR),len(TH))); n=max(1,200//len(TH))
    for i in range(0,len(GR),n): g=GR[i:i+n]; E[i:i+n]=evs(p,v,y,st,[(float(a),float(b)) for a in g for b in TH]).reshape(len(g),-1); p.mp.clear()
    W=np.pad(E,1,constant_values=np.inf); nb=np.min([W[1+i:W.shape[0]-1+i,1+j:W.shape[1]-1+j] for i in (-1,0,1) for j in (-1,0,1) if (i,j)!=(0,0)],0); I=sorted([(E[i,j],i,j) for i,j in zip(*np.where(E<=nb)) if E[i,j]<max(20*lim,1e-5)])[:24]; o=[]
    for e,i,j in I:
        da=.5*(GR[min(i+1,len(GR)-1)]-GR[max(i-1,0)]); f=lambda q:float(evs(p,v,y,st,[(min(1.,max(0.,float(GR[i]+da*q[0]))),min(1.,max(0.,float(TH[j]+q[1]/16))) if st>1 else 0.)])[0])
        r=minimize(f,[0.,0.],method='Nelder-Mead',options=dict(maxfev=60,xatol=1e-3,fatol=1e-9,initial_simplex=[[0,0],[.6,0],[0,.6]])); q=r.x; a=min(1.,max(0.,float(GR[i]+da*q[0]))); b=min(1.,max(0.,float(TH[j]+q[1]/16))) if st>1 else 0.; e2=min(r.fun,e); p.mp.clear()
        if r.fun>e: a,b=float(GR[i]),float(TH[j])
        if all(abs(a-x)>1e-4 or abs(b-z)>.02 for _,x,z in o): o.append((e2,a,b))
    return st,sorted(o)
if __name__=='__main__':
    f0,fo,sl,TL,RD=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]); d=pickle.load(open(f0,'rb')); NE=d['NE']; p=Pop(NE,5); p.B=d['B']; p.n=p.B.shape[1]; v=(OPT[NE]-sl)/(SC*SC*1e3); y=d['y']; pts=[[tuple(map(float,q)) for q in P] for P in d['pts']]; t0=time.time(); mar=max(d['margin'],1e-7)
    for rd in range(RD):
        with get_context('spawn').Pool(8) as W: R=dict(W.map(scan2,[(p.B,v,y,st,mar,NE) for st in range(1,9)],chunksize=1))
        new={st:[(a,b) for e,a,b in R[st] if e<mar/3][:14] for st in R}
        print('round',rd,'basis',p.n,'points',[len(q) for q in pts],'worst per link',[float('%.1e'%R[st][0][0]) if R[st] else 'ok' for st in range(1,9)],'added',[len(new[st]) for st in range(1,9)],'%.0fs'%(time.time()-t0),flush=True)
        if not any(new.values()): print('ALL MINIMA ABOVE A THIRD OF THE MARGIN',flush=True); break
        for st in new: pts[st-1]+=new[st]
        while True:
            C=PD(p,v,1e3); [C.add(st,pts[st-1]) for st in range(1,9)]; y=np.zeros(C.tot)
            for st in range(1,8): y[st*C.nv-1]=1.
            y[-1]=-5.; y,X,g=run(C,y,2000,fo+'.tmp',None,verbose=False,stop=lambda y,g,rp:(y[-1]+g<-1e-5 and g<.03*abs(y[-1]) and rp<1e-6) or (y[-1]>0 and g<.5*y[-1])); e,V,w=missing(C,X); mar=max(y[-1],1e-8)
            print('   solved: margin %.3e gap %.1e missing %s basis %d %.0fs'%(y[-1],g,np.array2string(e[:4],precision=1),p.n,time.time()-t0),flush=True)
            pickle.dump(dict(NE=NE,B=p.B,v=v,y=y,pts=pts,margin=y[-1],gap=g,slack=sl),open(fo,'wb'))
            if y[-1]>0 or time.time()-t0>TL: break
            p.B=np.linalg.qr(np.hstack([p.B,V[:,:3]]))[0]; p.n=p.B.shape[1]
        if time.time()-t0>TL: print('time is up',flush=True); break
