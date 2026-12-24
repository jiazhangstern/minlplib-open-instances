"""independent check of a waternd design: heads and flows by high-precision Newton (mpmath-free, scipy fsolve polish in long double not needed), then EVERY raw GAMS row and bound evaluated from the text. args: name designfile"""
import sys,re,numpy as np
sys.argv,av=['x'],sys.argv; from wnd import *; from scipy.optimize import root
from scipy.sparse import lil_matrix; from scipy.sparse.linalg import spsolve
nm,fn=av[1],av[2]; M,hs,PI,dem=net(nm); fixed=[i for i,h in enumerate(hs) if h in M['fx']]; dem=finish(dem,fixed); c=[int(t) for t in open(fn).read().split()[:len(PI)]]
N=len(hs); H=np.array([M['fx'].get(h,M['up'].get(h,100.)) for h in hs],float); free=[i for i in range(N) if i not in fixed]; ix={i:k for k,i in enumerate(free)}; nF=len(free); nP=len(PI)
A=np.array([PI[p][4][c[p]] for p in range(nP)]); g=np.array([PI[p][2]*A[p]**2.435 for p in range(nP)]); q=.3*A
def F(H,q):
    r=np.zeros(nP+nF)
    for p,t in enumerate(PI): r[p]=np.sign(q[p])*abs(q[p])**1.852/g[p]-(H[t[0]]-H[t[1]])
    for i in free: r[nP+ix[i]]=-dem[i]
    for p,t in enumerate(PI):
        if t[1] in ix: r[nP+ix[t[1]]]+=q[p]
        if t[0] in ix: r[nP+ix[t[0]]]-=q[p]
    return r
for it in range(300):
    r=F(H,q); J=lil_matrix((nP+nF,nP+nF))
    for p,t in enumerate(PI):
        J[p,p]=1.852*max(abs(q[p]),1e-12)**.852/g[p]
        if t[0] in ix: J[p,nP+ix[t[0]]]=-1; J[nP+ix[t[0]],p]=-1
        if t[1] in ix: J[p,nP+ix[t[1]]]=1; J[nP+ix[t[1]],p]=1
    d=spsolve(J.tocsc(),-r); s=1.; n0=np.linalg.norm(r)
    while s>1e-6:
        q2=q+s*d[:nP]; H2=H.copy(); H2[free]+=s*d[nP:]
        if np.linalg.norm(F(H2,q2))<n0 or n0<1e-9: break
        s*=.5
    q,H=q2,H2
    if np.abs(d).max()<1e-14: break
print('hydraulic residual %.1e after %d steps'%(np.abs(F(H,q)).max(),it))
V={}
for i,h in enumerate(hs): V['x%d'%h]=H[i]
for p,t in enumerate(PI):
    V['x%d'%t[7]]=q[p]; V['x%d'%t[8]]=A[p]
    for k,b in enumerate(t[6]): V['b%d'%b]=1. if k==c[p] else 0.
cost=sum(PI[p][5][c[p]] for p in range(nP)); V['objvar']=cost; S=lambda a,b:np.sign(a)*abs(a)**b; w=(0,'');wr=(0,'')
for n,t,o,r in M['E']:
    e=re.sub(r'\s+','',t).replace('SignPower','S_'); e=re.sub(r'\b(objvar|[xb]\d+)\b',r'V["\1"]',e); v=eval(e,{'V':V,'S_':S})-float(r); v=abs(v) if o=='E' else max(v,0) if o=='L' else max(-v,0); w=max(w,(v,n))
    if 'SignPower' in t: qn=re.search(r'SignPower\((x\d+)',re.sub(r'\s+','',t))[1]; wr=max(wr,(v/max(abs(V[qn])**1.852,1e-30),n))
bd=0; mar=1e9
for D_,sg in ((M['lo'],-1),(M['up'],1)):
    for j,b in D_.items():
        k='x%d'%j
        if k in V: bd=max(bd,sg*(V[k]-b)); mar=min(mar,-sg*(V[k]-b))
for j,b in M['fx'].items(): bd=max(bd,abs(V['x%d'%j]-b))
print(nm,'cost %.6f'%cost,'rows',len(M['E']),'largest row violation %.2e %s'%w,'relative in the head-loss rows %.2e %s'%wr,'bound violation %.2e'%max(bd,0),'variables',len(V))
