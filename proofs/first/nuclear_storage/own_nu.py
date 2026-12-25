"""own numerical test of a storage certificate, no code shared with verify.py/chk.cpp: splines by scipy, true power steps computed here.
own_nu.py CERT.pkl NAME BOUND : follows random and good loadings through the graph; every node inequality, every step inequality and the final sum must hold"""
import sys,os,pickle,numpy as np; W=os.path.join(os.path.dirname(os.path.abspath(__file__)),'deps'); sys.path[:0]=[W+'/work',W+'/prior/scripts',W]; cert,nm,B=os.path.abspath(sys.argv[1]),sys.argv[2],float(sys.argv[3]); os.chdir(W)
from nbcert import facts; from scipy.interpolate import BSpline
F=facts(nm); n,T,m=F['n'],F['T'],F['nf']; G=np.array([[float(v) for v in r] for r in F['G']]); a=float(F['al']); f=float(F['f']); z=pickle.load(open(cert,'rb')); v=np.load(cert+'.v.npy'); kn=np.array(z['kn'],float); t_=np.r_[[kn[0]]*3,kn,[kn[-1]]*3]; nb=len(kn)+2; g=np.array(z['g'],float); iv=[np.array(e,float) for e in z['iv']]
S=lambda c:BSpline(t_,c,3); psi=S(g[1:1+nb]); vt=[(t,q) for t in range(1,T) for q in range(len(iv[t])-1)]; vid={x:i for i,x in enumerate(vt)}; ac={(e['t'],e['q'],e['q2']):(i,e) for i,e in enumerate(z['act'])}
def Sf(t,q,i): j=1+nb+(vid[t,q]*n+i)*nb; return S(g[j:j+nb])
rng=np.random.default_rng(3); worst=-9; ws=-9; wf=-9; cnt=0; tried=0; kbest=0; iu=np.triu_indices(4)
def cyc(d1):
    K=1.2-d1; P=[];k=[]; D=[d1]
    for t in range(T):
        w,V=np.linalg.eig(K[:,None]*G); j=w.real.argmax(); p=np.abs(V[:,j].real); p/=p.sum(); P.append(p); k.append(w[j].real); K=K-a*p; D.append(1.2-K)
    return np.array(P),np.array(k),D
import time; t0=time.time()
while time.time()-t0<40 and cnt<1500:
    # equilibrium of a random reload pattern (chains of length n/m), found by fixed-point iteration; small random disturbances of the start state keep the d_1 >= d_T(predecessor)
    tried+=1; r=rng.random(); d=(rng.uniform(0,.6,n)*(rng.random(n)>rng.random()) if r<.5 else np.linspace(0,rng.uniform(.05,.8),n)[rng.permutation(n)] if r<.8 else rng.exponential(.08,n).clip(0,1.1)); d=d*rng.uniform(0,1)**.5
    P,k,D=cyc(d)
    if P.max()>f or k[-1]<=0 or max(q.max() for q in D)>1.2: continue
    kT=k[T-1]; kbest=max(kbest,kT) ; run=True; tot=0; q=0
    if kT<iv[-1][0]: 
        # below KLO nothing is claimed; the node and step inequalities still hold wherever the slices cover k
        pass
    path=[]
    for t in range(T):
        s=np.searchsorted(iv[t],k[t],side='right')-1
        if s<0 or s>=len(iv[t])-1: run=False; break
        path.append(s)
    if not run: continue
    cnt+=1; ex=0.
    for t in range(T):
        i_,e=ac[t,path[t],path[t+1] if t<T-1 else -1]; k0,k1=e['k0'],e['k1']; h=(k[t]-(k0+k1)/2)/((k1-k0)/2); assert abs(h)<=1+1e-9; x=np.asarray(e['x'][:10*n],float).reshape(n,10); Pn=n*P[t]; Ph=n*(G@P[t]); w=np.stack([np.ones(n),Pn,10*(Ph-Pn),np.full(n,h)],1); Q=np.zeros((n,4,4)); Q[:,iu[0],iu[1]]=x; Q[:,iu[1],iu[0]]=x; qf=np.einsum('ni,nij,nj->n',w,Q,w)
        dd=D[t]; dn=D[t+1]; s1=np.array([psi(dd[i]) if t==0 else Sf(t,path[t],i)(dd[i]) for i in range(n)]); s2=np.array([psi(dd[i]) if t==T-1 else Sf(t+1,path[t+1],i)(dn[i]) for i in range(n)]); V=s2-s1-qf+((100/n)*k[t] if t==T-1 else 0)
        if (V-v[i_]).max()>worst: j=(V-v[i_]).argmax(); W_=(t,int(j),float(dd[j]),float(Pn[j]),float(k[t]))
        worst=max(worst,(V-v[i_]).max()); ws=max(ws,qf.sum()-(g[0] if t==0 else 0)); ex+=v[i_].sum()
    F_=100*kT+sum(psi(D[T-1])-psi(D[0])); wf=max(wf,F_-g[0]-ex)
print(nm,'loadings tried',tried,'followed',cnt,'largest k_T %.6f (bound %.9f)'%(kbest,B),'| node value minus verified bound, max %.2e | step sum minus C, max %.2e | final sum minus bound, max %.2e'%(worst,ws,wf),'| all must be <= about 0 | worst at (step,node,d,P,k)',W_)
