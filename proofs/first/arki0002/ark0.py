"""structure of arki0002: parameters t (480) in boxes, 912 terms tanh((t_i+t_j)/2), 152 outputs = sums of terms, objective sum (output-target)^2"""
import sys,collections; from show import *; import scipy.sparse as sp
P=read('arki0002'); n=P.n; tgt={}
for t in P.obj[1:]:
    b=t[1]
    if b[0]=='v': tgt[b[1]]=0.
    else: vs=[a for a in b[1:] if a[0]=='v'][0][1]; c=[a for a in b[1:] if a[0]=='n']; tgt[vs]=-float(c[0][1]) if c else 0.
sg={}
for i in range(912): zv=[j for j,c in P.J[i].items() if c==0][0]; ov=[j for j,c in P.J[i].items() if c][0]; sg[zv]=ov
lin=[(P.J[i],P.cl[i]) for i in range(912,P.m)]
par=[j for j in range(n) if P.lb[j]>-9]; ip={j:i for i,j in enumerate(par)}; L=np.array([P.lb[j] for j in par]);U=np.array([P.ub[j] for j in par])
E_=[];zi={}
for J,c in lin[:912]: z=[j for j in J if j in sg][0]; o=[ip[j] for j in J if j!=z]; assert len(o)==2 and c==0 and all(J[j]==-J[z] for j in J if j!=z); zi[sg[z]]=len(E_); E_.append(sorted(o,key=lambda a:-L[a]))   # (p,n)
E_=np.array(E_); K=[];tg=[]; own=np.zeros(912,int)
for J,c in lin[912:]: y=[j for j in J if j in tgt][0]; e=[zi[j] for j in J if j!=y]; assert c==0 and all(J[j]==-J[y] for j in J if j!=y); own[e]=len(K); K.append(e); tg.append(tgt[y])
tg=np.array(tg); nK=152
from scipy.sparse.csgraph import connected_components as cc
nc,lb=cc(sp.coo_matrix((np.ones(912),(E_[:,0],E_[:,1])),(480,480)),directed=False)
def rdsol(f):
    d={l.split()[0]:float(l.split()[1]) for l in open(f) if len(l.split())>=2}; return np.array(solx(P,d))
Xb=rdsol(ROOT+'/../../../solutions/points/arki0002.sol'); tb=Xb[par]
def Y(t): return np.bincount(own,np.tanh((t[E_[:,0]]+t[E_[:,1]])/2),152)
def val(t): return ((Y(t)-tg)**2).sum()
