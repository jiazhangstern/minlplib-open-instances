import re,subprocess,sys; from show import *; from ledger import rec; import numpy as np
nz=lambda r:{j:c for j,c in r.items() if c}; P=read('trainf'); X=np.array(min([solx(P,z) for z in readsol('trainf').values()],key=lambda x:objective(P,x))); UB=objective(P,X); N=10000; h2=nz(P.J[2])[10000]*-1; h=2*h2
# exact structure check on random points
rng=np.random.default_rng(0); num=r'([\d.e-]+)'; q=re.match(r'\(\(%s\*\(x0\^2.0\)\) \+ \(%s\*x0\)\)'%(num,num),s(P.con[0])); c2=float(q.group(1))/h2; al=float(q.group(2)); ga=float(re.search(r'\(-%s\*x0\)'%num,s(P.con[2])).group(1)); sg=al+ga; c1=(al-ga)/h; c0=-P.cl[2]/h; print('alpha+gamma',repr(sg)); print('h',h,'T',h*(N+1),'drag',c0,c1,c2)
D=lambda v:c0+c1*v+c2*v*v; x=rng.normal(size=P.n); v,w=x[:N],x[N:2*N]+x[2*N:3*N]; sin=sg/2*v+h2*D(v)-h2*w; sout=sg/2*v-h2*D(v)+h2*w; e=0
for k in range(2,N+1): i=k-2; e=max(e,abs((activity(P,k,x)-P.cl[k])-(sin[i+1]-sout[i])))
s0=P.cl[0]+h2*c0; sN=-(P.cl[1]+h2*c0); e=max(e,abs((activity(P,0,x)-P.cl[0])-(sin[0]-s0)),abs((activity(P,1,x)-P.cl[1])-(-sout[-1]+sN))); pos=0; 
for k in range(10001,20001): i=k-10001; J=nz(P.J[k]); assert P.cl[k]==P.cu[k]==0 and J=={**{i:-h2},**({i-1:-h2} if i else {}),30000+i:1.,**({30000+i-1:-1.} if i else {})}
assert nz(P.J[20001])=={9999:-h2,39999:-1.} and P.cl[20001]==P.cu[20001]==-2; m=re.findall(num+r'\*x(\d+)\)\*x(\d+)\)',s(P.obj)); co=float(m[0][0]); print('objective scale',co/h2); assert len(m)==N and all(float(a)==co and int(b)==int(c)+N for a,b,c in m); assert abs(objective(P,x)-co*(x[N:2*N]*v).sum())<1e-9
assert all(P.lb[j]==0 and P.ub[j]==10 for j in range(N,2*N)) and all(P.lb[j]==-2 and P.ub[j]==0 for j in range(2*N,3*N)); print('recursion mismatch',e,'s0',s0,'sN',sN,'UB',UB,'viol',violation(P,X)); assert e<1e-13
V=X[:N]; vs=np.median(V[(V>2)]); mu=(D(vs)+vs*(c1+2*c2*vs))/2; i0=int(np.where(abs(V-vs)<1e-6)[0].max()); p=-vs/2
for i in range(i0,N): a=X[N+i]; p+=h*(mu-a/2+p*(c1+2*c2*V[i]))
print('singular speed',vs,'mu',mu,'end of cruise',i0,'terminal costate',p,flush=True)
def run(mu,p,kap,G): r=subprocess.run(['./trainf',str(N)]+[repr(float(z)) for z in (h,c0,c1,c2,s0,sN,2.,mu,p,kap)]+[str(G),repr(1/sg)],capture_output=True,text=True).stdout.split(); r=[float(z) for z in r]; r[0]*=min(1.,co/h2); return r
if __name__=='__main__':
    best=None
    for kap in (0.,.3,1.,3.): r=run(mu,p,kap,1000); print('kappa',kap,'G 1000 bound',r,'UB',UB,flush=True); best=max(best or (-9,),(r[0],kap))
    kap=best[1]
    for G in (3000,8000):
        r=run(mu,p,kap,G); print('G',G,'bound',r,'gap',UB-r[0],flush=True)
        if UB-r[0]<8e-5*UB: break
    z=rec('trainf',r[0],'numeric-cert','value-function certificate: 1-d state after eliminating the trapezoid rule, distance and end speed priced, piecewise-linear value function with checked vertices and curvature allowance (grid 1/%d)'%G,x=list(X)); print({k:z[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
