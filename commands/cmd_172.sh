# recorded: trainf
cd . && cat > trainf.c <<'EOF'
// Lower-bound DP for trainf.  Stage i: s -> s', v=(s+s')/2, w=(s'-s)/h+D(v), D=.3+c1 v+c2 v^2, w=a+b, a in[0,10], b in[-2,0], cost (h/2) a v, distance h v priced with mu.
// V_i piecewise linear on a grid; every polygon of (grid cells) x (control strips) has its vertices checked; err covers curvature inside a polygon.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static double h,c0,c1,c2,mu; static inline double D(double v){return c0+v*(c1+c2*v);} 
static inline double cost(double s,double t,double w){double v=.5*(s+t),a; if(v>=0) a=w>0?w:0; else a=w+2<10?w+2:10; if(a<0)a=0; return h*v*(.5*a-mu);}
static inline double fwd(double s,double w){double t=s+h*(w-D(s)); for(int i=0;i<4;i++){double v=.5*(s+t); t-=(t-s-h*(w-D(v)))/(1+.5*h*(c1+2*c2*v));} return t;}
static inline double bwd(double t,double w){double s=t-h*(w-D(t)); for(int i=0;i<4;i++){double v=.5*(s+t); s-=(t-s-h*(w-D(v)))/(-1+.5*h*(c1+2*c2*v));} return s;}
int main(int argc,char**argv){
  int N=atoi(argv[1]); h=atof(argv[2]); c0=atof(argv[3]); c1=atof(argv[4]); c2=atof(argv[5]); double s0=atof(argv[6]),sN=atof(argv[7]),dist=atof(argv[8]); mu=atof(argv[9]); double p=atof(argv[10]),kap=atof(argv[11]); int G=atoi(argv[12]); // G cells per unit
  double ds=1./G; int L=(int)ceil(4.3*G),U=(int)ceil(3.95*G),M=L+U+1; double *V=malloc(M*8),*W=malloc(M*8); 
  #define S(k) (((k)-L)*ds)
  if(D(S(0))<=10.5||D(S(M-1))<=10.05){puts("domain");return 1;}
  for(int k=0;k<M;k++){double d=S(k)-sN; V[k]=p*d+kap*d*d;} 
  // terminal function must be <=0 at sN as an interpolated value
  {double x=(sN/ds)+L; int k=floor(x); double f=x-k,z=V[k]*(1-f)+V[k+1]*f; for(int q=0;q<M;q++) V[q]-=z>0?z:0;}
  double err=ds*ds/16+h*ds*ds*2.5+1e-12, ctl[4]={-2,0,8,10}, low=0; 
  for(int i=N-1;i>=0;i--){
    #define VI(t) ({double _x=(t)/ds+L; int _k=(int)_x; if(_k<0)_k=0; if(_k>M-2)_k=M-2; double _f=_x-_k; V[_k]*(1-_f)+V[_k+1]*_f;})
    for(int k=0;k<M;k++){ double s=S(k),b=1e30; 
      for(int j=0;j<4;j++){double t=fwd(s,ctl[j]); if(t<S(0)) continue; double z=cost(s,t,ctl[j])+VI(t); if(z<b)b=z;}
      double lo=fwd(s,-2),hi=fwd(s,10); int a=(int)ceil(lo/ds+L),e=(int)floor(hi/ds+L); if(a<0)a=0; if(e>M-1)e=M-1;
      for(int l=a;l<=e;l++){double t=S(l),w=(t-s)/h+D(.5*(s+t)); double z=cost(s,t,w)+V[l]; if(z<b)b=z;}
      W[k]=b-err; }
    double mx=0;
    #define CHK(s,t,w,vt) {double _x=(s)/ds+L; if(_x>=0&&_x<=M-1){int _k=(int)_x; if(_k>M-2)_k=M-2; double _f=_x-_k,_d=W[_k]*(1-_f)+W[_k+1]*_f-(cost(s,t,w)+(vt)-err); if(_d>0){W[_k]-=_d;W[_k+1]-=_d; if(_d>mx&&fabs(s)<2.5)mx=_d;}}}
    for(int l=0;l<M;l++) for(int j=0;j<4;j++){double t=S(l),s=bwd(t,ctl[j]); CHK(s,t,ctl[j],V[l]);}
    for(int j=0;j<4;j++){double t=.5*h*(ctl[j]-c0); CHK(-t,t,ctl[j],VI(t));}
    low+=mx; double*T=V;V=W;W=T;
  }
  double x=s0/ds+L; int k=floor(x); double f=x-k; printf("%.10f %.3e %.3e\n",V[k]*(1-f)+V[k+1]*f+mu*dist-1e-9,low,N*err); return 0;}
EOF
clang -O3 -ffp-contract=off -march=native -o trainf trainf.c -lm && cat > trainf.py <<'EOF'
import re,subprocess,sys; from show import *; from ledger import rec; import numpy as np
nz=lambda r:{j:c for j,c in r.items() if c}; P=read('trainf'); X=np.array(min([solx(P,z) for z in readsol('trainf').values()],key=lambda x:objective(P,x))); UB=objective(P,X); N=10000; h2=nz(P.J[2])[10000]*-1; h=2*h2
# exact structure check on random points
rng=np.random.default_rng(0); num=r'([\d.e-]+)'; q=re.match(r'\(\(%s\*\(x0\^2.0\)\) \+ \(%s\*x0\)\)'%(num,num),s(P.con[0])); c2=float(q.group(1))/h2; c1=(float(q.group(2))-1)/h2; c0=-P.cl[2]/h; print('h',h,'T',h*(N+1),'drag',c0,c1,c2)
D=lambda v:c0+c1*v+c2*v*v; x=rng.normal(size=P.n); v,w=x[:N],x[N:2*N]+x[2*N:3*N]; sin=v+h2*D(v)-h2*w; sout=v-h2*D(v)+h2*w; e=0
for k in range(2,N+1): i=k-2; e=max(e,abs((activity(P,k,x)-P.cl[k])-(sin[i+1]-sout[i])))
s0=P.cl[0]+h2*c0; sN=-(P.cl[1]+h2*c0); e=max(e,abs((activity(P,0,x)-P.cl[0])-(sin[0]-s0)),abs((activity(P,1,x)-P.cl[1])-(-sout[-1]+sN))); pos=0; 
for k in range(10001,20001): i=k-10001; J=nz(P.J[k]); assert P.cl[k]==P.cu[k]==0 and J=={**{i:-h2},**({i-1:-h2} if i else {}),30000+i:1.,**({30000+i-1:-1.} if i else {})}
assert nz(P.J[20001])=={9999:-h2,39999:-1.} and P.cl[20001]==P.cu[20001]==-2; m=re.findall(num+r'\*x(\d+)\)\*x(\d+)\)',s(P.obj)); assert len(m)==N and all(abs(float(a)-h2)<1e-15 and int(b)==int(c)+N for a,b,c in m); assert abs(objective(P,x)-h2*(x[N:2*N]*v).sum())<1e-9
assert all(P.lb[j]==0 and P.ub[j]==10 for j in range(N,2*N)) and all(P.lb[j]==-2 and P.ub[j]==0 for j in range(2*N,3*N)); print('recursion mismatch',e,'s0',s0,'sN',sN,'UB',UB,'viol',violation(P,X)); assert e<1e-13
V=X[:N]; vs=np.median(V[(V>2)]); mu=(D(vs)+vs*(c1+2*c2*vs))/2; i0=int(np.where(abs(V-vs)<1e-6)[0].max()); p=-vs/2
for i in range(i0,N): a=X[N+i]; p+=h*(mu-a/2+p*(c1+2*c2*V[i]))
print('singular speed',vs,'mu',mu,'end of cruise',i0,'terminal costate',p,flush=True)
def run(mu,p,kap,G): r=subprocess.run(['./trainf',str(N)]+[repr(float(z)) for z in (h,c0,c1,c2,s0,sN,2.,mu,p,kap)]+[str(G)],capture_output=True,text=True).stdout.split(); return [float(z) for z in r]
if __name__=='__main__':
    best=None
    for kap in (0.,.3,1.,3.): r=run(mu,p,kap,1000); print('kappa',kap,'G 1000 bound',r,'UB',UB,flush=True); best=max(best or (-9,),(r[0],kap))
    kap=best[1]
    for G in (3000,8000):
        r=run(mu,p,kap,G); print('G',G,'bound',r,'gap',UB-r[0],flush=True)
        if UB-r[0]<8e-5*UB: break
    z=rec('trainf',r[0],'numeric-cert','value-function certificate: 1-d state after eliminating the trapezoid rule, distance and end speed priced, piecewise-linear value function with checked vertices and curvature allowance (grid 1/%d)'%G,x=list(X)); print({k:z[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
EOF
(nohup .venv/bin/python trainf.py > runs/trainf.log 2>&1 &); sleep 75; cat runs/trainf.log
