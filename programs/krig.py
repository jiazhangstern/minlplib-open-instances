"""kriging_peaks-full500: f(x)=c0+c1*sum_i w_i g(d_i), d_i=a(x0-p_i)^2+b(x1-q_i)^2, g(d)=s(1+t+t^2/3)e^{-t}, t=sqrt(5d)  (Matern 5/2).
g is decreasing, g'(d)=-(5s/6)(1+t)e^{-t} increasing: exact ranges on boxes. Mean-value bound, double precision with 1e-9 margin."""
from ivbb import *; from ledger import rec; from egx import num; from lowd import polish; import re,time
nm='kriging_peaks-full500'; P=read(nm); from show import s
A=[];W=np.zeros(500); idx={}
# structure is read numerically: evaluate rows and fit nothing -- parse coefficients from the expression text
for k in range(P.m):
    t=s(P.con[k]) if P.con[k] else ''
    m=re.fullmatch(r'\(\((\S+?)\*\(\((\S+?)-x0\)\^2\)\) \+ \((\S+?)\*\(\((\S+?)-x1\)\^2\)\)\)',t)
    if m: j=next(j for j,c in P.J[k].items() if c==-1); idx[j]=len(A); A.append([float(m[i]) for i in (1,2,3,4)])
A=np.array(A); rows={}; sg=None
for k in range(P.m):
    t=s(P.con[k]) if P.con[k] else ''
    m=re.fullmatch(r'\(\(\((\S+?)\*\(\(2\.23606797749979\*sqrt\(x(\d+)\)\) \+ \(1\.66666666666667\*x\2\)\)\) \+ (\S+?)\)\*exp\(\(-2\.23606797749979\*sqrt\(x\2\)\)\)\)',t)
    if m: assert m[1]==m[3]; sg=float(m[1]); rows[next(j for j,c in P.J[k].items() if c==-1)]=idx[int(m[2])]
assert len(A)==500==len(rows)
lin=[k for k in range(P.m) if not P.con[k] or (P.con[k][0]=='n' and float(P.con[k][1])==0)]; assert len(lin)<=4; k1=next(k for k in lin if len(P.J[k])>100); out=next(j for j in P.J[k1] if j not in rows); 
for j,c in P.J[k1].items():
    if j!=out: W[rows[j]]=-c/P.J[k1][out]
b1=P.cl[k1]/P.J[k1][out]; k2=next(k for k in lin if k!=k1 and out in P.J[k]); o2=next(j for j in P.J[k2] if j!=out); c1=-P.J[k2][out]/P.J[k2][o2]; c0=P.cl[k2]/P.J[k2][o2]+c1*b1; assert {j:c for j,c in P.g.items() if c}=={o2:1.} and not P.obj or P.obj[0]=='n'
W=W*c1; t5=2.23606797749979; g=lambda d:sg*(1+t5*np.sqrt(d)+1.66666666666667*d)*np.exp(-t5*np.sqrt(d)); f=lambda x:c0+W@g(A[:,0]*(x[0]-A[:,1])**2+A[:,2]*(x[1]-A[:,3])**2)
BX=[]; IN=[]
for i in (0,1):
    k=next(k for k in lin if i in P.J[k]); j=next(j for j in P.J[k] if j!=i); a,b=-P.J[k][j]/P.J[k][i],P.cl[k]/P.J[k][i]; IN.append((j,a,b)); BX.append(sorted((a*P.lb[j]+b,a*P.ub[j]+b)))
BL=np.array([b[0]-1e-12 for b in BX]);BU=np.array([b[1]+1e-12 for b in BX]); FR=[j for j,_,_ in IN]; back=lambda u:[(u[i]-IN[i][2])/IN[i][1] for i in (0,1)]
sol=[solx(P,d) for d in readsol(nm).values()]; x=min(sol,key=lambda x:objective(P,x)); print('listed',objective(P,x),'mine at same point',f(x[:2]),'viol %.1e'%violation(P,x),'box',BL,BU)
rng=np.random.default_rng(0); G=Prog(P,FR); assert not G.un and not G.rest; mx=max(abs(objective(P,point(P,G,back(u)))-f(u)) for u in rng.uniform(BL+1e-9,BU-1e-9,(30,2))); print('formula vs model on 30 random points: max diff %.1e'%mx); assert mx<1e-9
from scipy.optimize import minimize
u=minimize(lambda u:f(np.clip(u,BL,BU)),x[:2],method='Nelder-Mead',options=dict(xatol=1e-12,fatol=1e-15)).x; y=point(P,G,np.clip(back(u),[P.lb[j] for j in FR],[P.ub[j] for j in FR])); ub=objective(P,y); eps=3e-5*abs(ub); print('polished',ub,'viol %.1e'%violation(P,y),u)
def bound(l,h):
    c=(l+h)/2;r=(h-l)/2; f0=np.full(len(l),c0);F=[];lo=np.full(len(l),c0); gl=np.zeros((2,len(l)));gh=np.zeros((2,len(l)))
    dl=np.zeros((500,len(l)));dh=np.zeros_like(dl);dc=np.zeros_like(dl); S=[]
    for i,(a,p) in enumerate(((A[:,0],A[:,1]),(A[:,2],A[:,3]))):
        u=l[:,i][None]-p[:,None]; v=h[:,i][None]-p[:,None]; m=np.where((u<=0)&(v>=0),0,np.minimum(abs(u),abs(v))); dl+=a[:,None]*m*m; dh+=a[:,None]*np.maximum(abs(u),abs(v))**2; dc+=a[:,None]*((u+v)/2)**2; S.append((2*a[:,None]*u,2*a[:,None]*v))
    q=lambda d:-(5*sg/6)*(1+t5*np.sqrt(d))*np.exp(-t5*np.sqrt(d)); a,b=q(dl),q(dh); val=c0+W@g(dc); mv=val.copy()          # g' in [a,b], both <=0
    nat=c0+(np.where(W[:,None]>0,W[:,None]*g(dh),W[:,None]*g(dl))).sum(0)
    for i in range(2):
        u,v=S[i]; p=np.stack([a*u,a*v,b*u,b*v]); lo_,hi_=p.min(0),p.max(0); wl=np.where(W[:,None]>0,W[:,None]*lo_,W[:,None]*hi_).sum(0); wh=np.where(W[:,None]>0,W[:,None]*hi_,W[:,None]*lo_).sum(0); mv-=np.maximum(abs(wl),abs(wh))*r[:,i]
    return np.maximum(nat,mv)-1e-9
L=[(BL[None],BU[None])]; n=0; t0=time.time()
while L and time.time()-t0<80:
    l,h=L.pop()
    if len(l)>1000: L.append((l[1000:],h[1000:])); l,h=l[:1000],h[:1000]
    n+=len(l); k=bound(l,h)<ub-eps; l,h=l[k],h[k]
    if len(l):
        i=(h-l).argmax(1); r=np.arange(len(l)); m=(l[r,i]+h[r,i])/2; h1=h.copy();h1[r,i]=m; l2=l.copy();l2[r,i]=m; L.append((np.concatenate([l,l2]),np.concatenate([h1,h])))
print('boxes',n,'finished',not L,'%.0fs'%(time.time()-t0))
if not L: r=rec(nm,ub-eps,'rigorous','box branch and bound on the 2 inputs with exact kernel ranges, %d boxes (double precision, 1e-9 margin)'%n,x=list(y)); print({k:r[k] for k in ('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
