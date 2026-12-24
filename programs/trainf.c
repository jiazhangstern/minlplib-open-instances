// Lower-bound DP for trainf.  Stage i: s -> s', v=(s+s')/2, w=(s'-s)/h+D(v), D=.3+c1 v+c2 v^2, w=a+b, a in[0,10], b in[-2,0], cost (h/2) a v, distance h v priced with mu.
// V_i piecewise linear on a grid; every polygon of (grid cells) x (control strips) has its vertices checked; err covers curvature inside a polygon.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static double h,c0,c1,c2,mu,hs; static inline double D(double v){return c0+v*(c1+c2*v);} 
static inline double cost(double s,double t,double w){double v=hs*(s+t),a; if(v>=0) a=w>0?w:0; else a=w+2<10?w+2:10; if(a<0)a=0; return h*v*(.5*a-mu);}
static inline double fwd(double s,double w){double t=s+h*(w-D(s)); for(int i=0;i<4;i++){double v=hs*(s+t); t-=(t-s-h*(w-D(v)))/(1+hs*h*(c1+2*c2*v));} return t;}
static inline double bwd(double t,double w){double s=t-h*(w-D(t)); for(int i=0;i<4;i++){double v=hs*(s+t); s-=(t-s-h*(w-D(v)))/(-1+hs*h*(c1+2*c2*v));} return s;}
int main(int argc,char**argv){
  int N=atoi(argv[1]); h=atof(argv[2]); c0=atof(argv[3]); c1=atof(argv[4]); c2=atof(argv[5]); double s0=atof(argv[6]),sN=atof(argv[7]),dist=atof(argv[8]); mu=atof(argv[9]); double p=atof(argv[10]),kap=atof(argv[11]); int G=atoi(argv[12]); hs=atof(argv[13]); // G cells per unit
  double ds=1./G; int L=(int)ceil(4.3*G),U=(int)ceil(3.95*G),M=L+U+1; double *V=malloc(M*8),*W=malloc(M*8),*dl=malloc(M*8); 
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
      for(int l=a;l<=e;l++){double t=S(l),w=(t-s)/h+D(hs*(s+t)); double z=cost(s,t,w)+V[l]; if(z<b)b=z;}
      W[k]=b-err; }
    for(int k=M-2;k>=0;k--) if(W[k]>1e29) W[k]=W[k+1];   // no admissible exit inside the grid: any value is valid
    double mx=0; for(int k=0;k<M;k++) dl[k]=0;
    #define CHK(s,t,w,vt) {double _x=(s)/ds+L; if(_x>=0&&_x<=M-1){int _k=(int)_x; if(_k>M-2)_k=M-2; double _f=_x-_k,_d=W[_k]*(1-_f)+W[_k+1]*_f-(cost(s,t,w)+(vt)-err); if(_d>dl[_k])dl[_k]=_d; if(_d>dl[_k+1])dl[_k+1]=_d; if(_d>mx&&fabs(s)<2.5)mx=_d;}}
    for(int l=0;l<M;l++) for(int j=0;j<4;j++){double t=S(l),s=bwd(t,ctl[j]); CHK(s,t,ctl[j],V[l]);}
    for(int j=0;j<4;j++){double t=.5*h*(ctl[j]-c0); CHK(-t,t,ctl[j],VI(t));}
    double dec=1-ds/0.15; for(int k=1;k<M;k++) if(dl[k-1]*dec>dl[k]) dl[k]=dl[k-1]*dec; for(int k=M-2;k>=0;k--) if(dl[k+1]*dec>dl[k]) dl[k]=dl[k+1]*dec; for(int k=0;k<M;k++) W[k]-=dl[k];
    low+=mx; double*T=V;V=W;W=T;
  }
  double x=s0/ds+L; int k=floor(x); double f=x-k; printf("%.10f %.3e %.3e\n",V[k]*(1-f)+V[k+1]*f+mu*dist-1e-9,low,N*err); return 0;}
