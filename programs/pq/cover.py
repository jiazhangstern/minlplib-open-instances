"""pq/cover.py start.pkl out.pkl seconds rounds [seed points only: test] : value functions for popdynm50 with rate points added where the links fail.
Each round: solve on the current points (pd.run), scan every link on a fine (tau,theta) grid in the scaling of the certificate, add the worst separated points. If the margin on the points is not positive, add missing curve shapes instead."""
import sys; sys.path.insert(0,'pq'); from pd import *
def scan(p,v,y,st,G,TH):
    r=[]; P=[(float(a),float(b)) for a in G for b in (TH if st>1 else [0.])]
    for i in range(0,len(P),200):
        C=Cen(p,v,1e3); C.add(st,P[i:i+200]); Q,_=C.unpack(y); L=C.Ls(st,Q,0.); e=np.linalg.eigvalsh(.5*(L+T_(L)))[:,0]; r+=[(float(a),*q) for a,q in zip(e,P[i:i+200])]
    return sorted(r)
def pick(r,own,m,tol):
    o=[]
    for e,a,b in r:
        if e>=tol or len(o)>=m: break
        if all(abs(a-x)>.02 or abs(b-z)>.2 for x,z in o) and (round(a,9),round(b,9)) not in own: o.append((a,b))
    return o
if __name__=='__main__':
    f0,fo,TL,RD=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]); d=pickle.load(open(f0,'rb')); NE=d['NE']; p=Pop(NE,5); p.B=d['B']; p.n=p.B.shape[1]; v=d['v']; y=d['y']; pts=[[tuple(map(float,q)) for q in P] for P in d['pts']]; t0=time.time()
    G=np.unique(np.r_[np.linspace(0,.5,120),np.linspace(.5,.98,90),np.linspace(.98,1,15)]); TH=np.linspace(0,1,9)
    for rd in range(RD):
        R={st:scan(p,v,y,st,G,TH) for st in range(1,9)}; tol=-1e-9; new={st:pick(R[st],{(round(a,9),round(b,9)) for a,b in pts[st-1]},14 if st>1 else 10,tol) for st in R}
        print('round',rd,'basis',p.n,'points',[len(q) for q in pts],'worst per link',[float('%.1e'%R[st][0][0]) for st in R],'added',[len(new[st]) for st in new],'%.0fs'%(time.time()-t0),flush=True)
        if not any(new.values()): print('NO VIOLATION ON THE SCAN GRID',flush=True); break
        for st in new: pts[st-1]+=new[st]
        while True:
            C=PD(p,v,1e3); [C.add(st,pts[st-1]) for st in range(1,9)]; y=np.zeros(C.tot)
            for st in range(1,8): y[st*C.nv-1]=1.
            y[-1]=-5.; y,X,g=run(C,y,3000,fo+'.tmp',None,verbose=False,stop=lambda y,g,rp:(y[-1]+g<-1e-5 and g<.03*abs(y[-1]) and rp<1e-6) or (y[-1]>0 and g<4*y[-1])); e,V,w=missing(C,X)
            print('   solved: margin %.3e gap %.1e missing %s basis %d %.0fs'%(y[-1],g,np.array2string(e[:4],precision=1),p.n,time.time()-t0),flush=True)
            pickle.dump(dict(NE=NE,B=p.B,v=v,y=y,pts=pts,margin=y[-1],gap=g),open(fo,'wb'))
            if y[-1]>0 or time.time()-t0>TL: break
            p.B=np.linalg.qr(np.hstack([p.B,V[:,:3]]))[0]; p.n=p.B.shape[1]
        if time.time()-t0>TL: print('time is up',flush=True); break
