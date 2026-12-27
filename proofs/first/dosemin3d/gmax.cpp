// upper bound of  h(p) = sum over the shots a of one centre of max(0, k_a + sum_i c_i D_{a,i}(p))  over a box of centre positions p.
// D_i(p) = q0 - a1 Phi(-b1+k1 r1) - a2 Phi(-b2+k2 r2),  r = sqrt(.001+sum_d (s_d p_d - c_d)^2).  Second-order Taylor bound in each subbox (and a third-order one with the exact second derivatives; the smaller counts):
// |F(p+d)-F(p)-F'(p)d| <= 1/2 |s d|^2 max over the range of r of max(|f''|,|f'|/r), f(r)=a Phi(-b+k r).   Rounding: margin 1e-9 is added at the end (sums of < 2000 terms below 10).
#include <cmath>
#ifndef PORTABLE
#include <immintrin.h>
#else
#include <cstring>
#endif
#include <queue>
#include <vector>
#include <algorithm>
using namespace std;
static int nv; static const double*Q; static const double S2=0.7071067811865476, IP=0.3989422804014327;
extern "C" void setq(int n,const double*q);
static inline double ph(double z){return IP*exp(-.5*z*z);}
#ifdef __AVX512F__
typedef double v4 __attribute__((vector_size(64))); extern "C" v4 _ZGVeN8v_exp(v4); static const int VL=8;
static inline v4 vexp(v4 a){return _ZGVeN8v_exp(a);} static inline v4 vsqrt(v4 a){ return (v4)_mm512_sqrt_pd((__m512d)a); } static inline v4 ld(const double*p){ return (v4)_mm512_loadu_pd(p); } static inline void sto(double*p,v4 a){_mm512_storeu_pd(p,(__m512d)a);}
#elif defined(PORTABLE)      // any processor: plain exp and sqrt
typedef double v4 __attribute__((vector_size(32))); static const int VL=4;
static inline v4 vexp(v4 a){for(int i=0;i<4;i++)a[i]=exp(a[i]);return a;} static inline v4 vsqrt(v4 a){for(int i=0;i<4;i++)a[i]=sqrt(a[i]);return a;} static inline v4 ld(const double*p){v4 a;memcpy(&a,p,32);return a;} static inline void sto(double*p,v4 a){memcpy(p,&a,32);}
#else
typedef double v4 __attribute__((vector_size(32))); extern "C" v4 _ZGVdN4v_exp(v4); static const int VL=4;
static inline v4 vexp(v4 a){return _ZGVdN4v_exp(a);} static inline v4 vsqrt(v4 a){ return (v4)_mm256_sqrt_pd((__m256d)a); } static inline v4 ld(const double*p){ return (v4)_mm256_loadu_pd(p); } static inline void sto(double*p,v4 a){_mm256_storeu_pd(p,(__m256d)a);}
#endif
static inline v4 vmax(v4 a,v4 b){return a>b?a:b;} static inline v4 vmin(v4 a,v4 b){return a<b?a:b;} static inline v4 vabs(v4 a){return a<0?-a:a;}
static inline v4 vph(v4 z){return IP*vexp(-.5*z*z);}
// coefficients as arrays, padded to a multiple of 4 : per shot type and term
#ifdef __AVX512F__
// normal cdf: Taylor series of order 8 about the nearest multiple of 1/16 in [-9,9]; outside the value 0 or 1 is off by < 2e-19.  Tested against erfc in cdftest: error < 1e-14.
static double TB[9][289]; static bool tb=false;
static void mk(){ for(int i=0;i<289;i++){ double z=(i-144)/16.,p=IP*exp(-.5*z*z); TB[0][i]=.5*erfc(-z*S2); double h0=1,h1=-z,f=1; for(int n=1;n<9;n++){ f*=n; TB[n][i]=p*h0/f; double h2=-z*h1-n*h0; h0=h1; h1=h2; } } tb=true; }
static inline v4 cdf(v4 z){ __m512d x=_mm512_max_pd(_mm512_set1_pd(-9),_mm512_min_pd(_mm512_set1_pd(9),(__m512d)z)); __m512d r=_mm512_roundscale_pd(_mm512_mul_pd(x,_mm512_set1_pd(16)),8); __m256i k=_mm256_add_epi32(_mm512_cvtpd_epi32(r),_mm256_set1_epi32(144)); v4 d=(v4)x-(v4)r/16.; v4 s=(v4)_mm512_i32gather_pd(k,TB[8],8); for(int n=7;n>=0;n--) s=s*d+(v4)_mm512_i32gather_pd(k,TB[n],8); return s; }
extern "C" double cdftest(int n){ if(!tb)mk(); double e=0; for(int i=0;i<n;i++){ double z[8],o[8]; for(int j=0;j<8;j++) z[j]=-12+24.*(i*8.+j)/(8.*n); sto(o,cdf(ld(z))); for(int j=0;j<8;j++) e=max(e,fabs(o[j]-.5*erfc(-z[j]*S2))); } return e; }
#endif
struct SoA{ vector<double> a,b,k,c0,s0,c1,s1,c2,s2; }; static vector<double> q0[2]; static SoA so[2][2]; static int NP;
static void build(){
#ifdef __AVX512F__
 mk();
#endif
 NP=(nv+VL-1)/VL*VL; for(int t=0;t<2;t++){ q0[t].assign(NP+VL,0.); for(int i=0;i<nv;i++) q0[t][i]=Q[38*i+19*t]; for(int m=0;m<2;m++){ SoA&s=so[t][m]; vector<double>*V[9]={&s.a,&s.b,&s.k,&s.c0,&s.s0,&s.c1,&s.s1,&s.c2,&s.s2}; for(int j=0;j<9;j++){ V[j]->assign(NP+VL,1.); for(int i=0;i<nv;i++) (*V[j])[i]=Q[38*i+19*t+(j<3?1+3*m+j:7+6*m+j-3)]; } for(int i=nv;i<NP;i++) s.a[i]=0; } } }
static double sum4(v4 x){double s=0;for(int i=0;i<VL;i++)s+=x[i];return s;}
static void ev(int t,double k,const double*c,const double*p,const double*h,double&f,double*g,double*H,double&cu,double&c3){
  static thread_local vector<double> zz; zz.resize(NP); f=k; v4 z0={},G0=z0,G1=z0,G2=z0,H0=z0,H1=z0,H2=z0,H3=z0,H4=z0,H5=z0,C2=z0,C3=z0,F0=z0; double cc[VL];
  for(int i=0;i<nv;i++) f+=c[i]*q0[t][i];
  for(int m=0;m<2;m++){ const SoA&s=so[t][m];
    for(int i=0;i<NP;i+=VL){ v4 ci; if(i+VL<=nv) ci=ld(c+i); else { for(int j=0;j<VL;j++) cc[j]=i+j<nv?c[i+j]:0; ci=ld(cc);} 
      v4 a=ld(&s.a[i]),b=ld(&s.b[i]),kk=ld(&s.k[i]),w0=ld(&s.s0[i]),w1=ld(&s.s1[i]),w2=ld(&s.s2[i]); v4 u0=w0*p[0]-ld(&s.c0[i]),u1=w1*p[1]-ld(&s.c1[i]),u2=w2*p[2]-ld(&s.c2[i]); v4 r2=.001+u0*u0+u1*u1+u2*u2,r=vsqrt(r2),z=kk*r-b; 
#ifdef __AVX512F__
      F0+=ci*a*cdf(z);
#else
      sto(&zz[i],z);
#endif
     
      v4 pz=vph(z),d=-ci*a*kk*pz/r,d2=ci*a*kk*kk*z*pz,x=(d2-d)/r2,v0=u0*w0,v1=u1*w1,v2=u2*w2; G0+=d*v0;G1+=d*v1;G2+=d*v2; H0+=x*v0*v0+d*w0*w0;H1+=x*v1*v1+d*w1*w1;H2+=x*v2*v2+d*w2*w2;H3+=x*v0*v1;H4+=x*v0*v2;H5+=x*v1*v2;
      if(h){ v4 R2=w0*w0*(h[0]*h[0])+w1*w1*(h[1]*h[1])+w2*w2*(h[2]*h[2]),R=vsqrt(R2)*(1+1e-12); v4 q=r-R,sm=z0+.0316227766,rl=vmax(q,sm),zl=kk*rl-b-1e-12,zh=kk*(r+R)-b+1e-12;
        v4 A=vabs(zl),B=vabs(zh); auto str=((zl<=0)&(zh>=0)); v4 lo=str?z0:vmin(A,B),hi=vmax(A,B); v4 Pl=vph(lo),Ph=vph(hi);    // range of |z|
        v4 one=z0+1.; v4 F1=Pl; v4 F2=((lo<=1)&(hi>=1))?z0+.24197072452:vmax(lo*Pl,hi*Ph); v4 F3=vmax(vabs(lo*lo-1)*Pl,vabs(hi*hi-1)*Ph); F3=((lo<=1.7320508075688774)&(hi>=1.7320508075688772))?vmax(F3,z0+.17848):F3; F2=F2*kk;F3=F3*kk*kk;
        v4 ac=vabs(ci*a)*kk*R2; C2+=.5*ac*vmax(F2,F1/rl); C3+=ac*R/6*(F3+1.155*(F2/rl+F1/(rl*rl))); } }

#ifndef __AVX512F__
    for(int i=0;i<nv;i++) if(c[i]!=0) f-=c[i]*s.a[i]*.5*erfc(-zz[i]*S2);
#endif
  }
  f-=sum4(F0);
  g[0]=sum4(G0);g[1]=sum4(G1);g[2]=sum4(G2);H[0]=sum4(H0);H[1]=sum4(H1);H[2]=sum4(H2);H[3]=sum4(H3);H[4]=sum4(H4);H[5]=sum4(H5);cu=sum4(C2)*(1+1e-10);c3=sum4(C3)*(1+1e-10); }
static double up1(double g,double H,double h){ g=fabs(g); if(H<0&&g<-H*h) return -.5*g*g/H; return g*h+.5*H*h*h; }   // max of g x + H x^2/2 on [-h,h]
struct N{double ub;double p[3],h[3];bool operator<(const N&o)const{return ub<o.ub;}};
// ns shots; types T, constants K, coefficients c (common); returns the upper bound, best value found in *lb at arg
extern "C" double gmax(int ns,const int*T,const double*K,const double*c,const double*lo,const double*hi,double tol,double floor_,int maxn,double*lb,double*arg,int*cnt){
  priority_queue<N> P; double best=0; N r; for(int d=0;d<3;d++){r.p[d]=.5*(lo[d]+hi[d]);r.h[d]=max(hi[d]-r.p[d],r.p[d]-lo[d])*(1+1e-13);arg[d]=r.p[d];} 
  auto bound=[&](N&n){ double s=0,v=0,G[3]={0,0,0}; for(int a=0;a<ns;a++){ double f,g[3],H[6],cu,c3; const double*h=n.h; ev(T[a],K[a],c,n.p,h,f,g,H,cu,c3); v+=max(0.,f); double e1=fabs(g[0])*h[0]+fabs(g[1])*h[1]+fabs(g[2])*h[2]+cu, e2=up1(g[0],H[0],h[0])+up1(g[1],H[1],h[1])+up1(g[2],H[2],h[2])+fabs(H[3])*h[0]*h[1]+fabs(H[4])*h[0]*h[2]+fabs(H[5])*h[1]*h[2]+c3; s+=max(0.,f+min(e1,e2)); if(f>0||ns==1) for(int d=0;d<3;d++)G[d]+=g[d]; } n.ub=s;
     if(v>best){best=v;for(int d=0;d<3;d++)arg[d]=n.p[d];}
     // one try: the point of the box in the direction of the gradient
     };
  bound(r); P.push(r); int n=1; double top=r.ub;
  while(n<maxn){ N x=P.top(); top=x.ub; if(top<=max(best+tol,floor_)) break; P.pop(); int d=0; for(int e=1;e<3;e++) if(x.h[e]>x.h[d]) d=e; N y=x,z=x; double hh=x.h[d]*.5; y.h[d]=z.h[d]=hh*(1+1e-13); y.p[d]=x.p[d]-hh; z.p[d]=x.p[d]+hh; bound(y);bound(z); y.ub=min(y.ub,x.ub); z.ub=min(z.ub,x.ub); P.push(y);P.push(z); n+=2; }
  top=P.top().ub; *lb=best; *cnt=n; return top+1e-9; }
extern "C" void vals(int t,int m,const double*p,double*out){ for(int j=0;j<m;j++) for(int i=0;i<nv;i++){ const double*q=Q+38*i+19*t; double f=q[0]; for(int k=0;k<2;k++){ const double*w=q+7+6*k; double u0=w[1]*p[3*j]-w[0],u1=w[3]*p[3*j+1]-w[2],u2=w[5]*p[3*j+2]-w[4]; f-=q[1+3*k]*.5*erfc(-(-q[2+3*k]+q[3+3*k]*sqrt(.001+u0*u0+u1*u1+u2*u2))*S2);} out[i*m+j]=f; } }
extern "C" void setq(int n,const double*q){nv=n;Q=q;build();}
// local ascent of h from p (heuristic, used only to find columns)
extern "C" double ascent(int ns,const int*T,const double*K,const double*c,const double*lo,const double*hi,double*p,int itm){
  auto val=[&](const double*x,double*G,double*D){ double v=0; for(int d=0;d<3;d++)G[d]=D[d]=0; for(int a=0;a<ns;a++){ double f,g[3],H[6],u,w; ev(T[a],K[a],c,x,nullptr,f,g,H,u,w); if(f>0){v+=f; for(int d=0;d<3;d++){G[d]+=g[d];D[d]+=H[d];}} } return v; };
  double G[3],D[3],v=val(p,G,D),st=1; for(int it=0;it<itm;it++){ double x[3],mv=0; for(int d=0;d<3;d++){ double w=hi[d]-lo[d],s=D[d]<-1e-9?-G[d]/D[d]:(G[d]>0?w:-w)*.25; if(G[d]==0)s=0; s=max(-.25*w,min(.25*w,s))*st; x[d]=max(lo[d],min(hi[d],p[d]+s)); mv+=fabs(x[d]-p[d]); } if(mv<1e-9)break; double G2[3],D2[3],u=val(x,G2,D2); if(u>v){ bool sm=u-v<1e-10; v=u; for(int d=0;d<3;d++){p[d]=x[d];G[d]=G2[d];D[d]=D2[d];} st=min(1.,st*2); if(sm)break; } else { st*=.4; if(st<1e-3)break; } } return v; }
// box around the part of [lo,hi] where h >= thr  (everything outside the returned box has h < thr, margin 1e-9).  res: boxes with half width below res[d] are not cut any more.  returns the number of boxes, 0 kept boxes -> *kept=0
extern "C" int level(int ns,const int*T,const double*K,const double*c,const double*lo,const double*hi,double thr,double res,int maxn,double*bl,double*bh,int*kept){
  vector<N> st; N r; for(int d=0;d<3;d++){r.p[d]=.5*(lo[d]+hi[d]);r.h[d]=max(hi[d]-r.p[d],r.p[d]-lo[d])*(1+1e-13);bl[d]=1e9;bh[d]=-1e9;} st.push_back(r); thr-=1e-9; int n=0; *kept=0; double w[3]; for(int d=0;d<3;d++)w[d]=max(1e-300,(hi[d]-lo[d])*res);
  while(!st.empty()){ N x=st.back(); st.pop_back(); bool in=true; for(int d=0;d<3;d++) if(x.p[d]-x.h[d]<bl[d]||x.p[d]+x.h[d]>bh[d]) in=false; if(in&&*kept) continue; n++;
    double s=0; for(int a=0;a<ns;a++){ double f,g[3],H[6],cu,c3; const double*h=x.h; ev(T[a],K[a],c,x.p,h,f,g,H,cu,c3); double e1=fabs(g[0])*h[0]+fabs(g[1])*h[1]+fabs(g[2])*h[2]+cu, e2=up1(g[0],H[0],h[0])+up1(g[1],H[1],h[1])+up1(g[2],H[2],h[2])+fabs(H[3])*h[0]*h[1]+fabs(H[4])*h[0]*h[2]+fabs(H[5])*h[1]*h[2]+c3; s+=max(0.,f+min(e1,e2)); }
    if(s<thr) continue; int d=-1; double q=1; for(int e=0;e<3;e++) if(x.h[e]/w[e]>q){q=x.h[e]/w[e];d=e;}
    if(d<0||n>=maxn){ for(int e=0;e<3;e++){bl[e]=min(bl[e],x.p[e]-x.h[e]);bh[e]=max(bh[e],x.p[e]+x.h[e]);} ++*kept; continue; }
    N y=x,z=x; double hh=x.h[d]*.5; y.h[d]=z.h[d]=hh*(1+1e-13); y.p[d]=x.p[d]-hh; z.p[d]=x.p[d]+hh; st.push_back(y);st.push_back(z); }
  for(int d=0;d<3;d++){bl[d]=max(bl[d],lo[d]);bh[d]=min(bh[d],hi[d]);} return n; }
// tables on the tiling: value, gradient and curvature bound (half box h) of every D_i at the m positions p
extern "C" void table(int t,int m,const double*p,const double*h,float*Vt,float*Gt,float*Ct){ for(int j=0;j<m;j++) for(int i=0;i<nv;i++){ const double*q=Q+38*i+19*t; double f=q[0],g[3]={0,0,0},cu=0; for(int e=0;e<2;e++){ double a=q[1+3*e],b=q[2+3*e],kk=q[3+3*e]; const double*w=q+7+6*e; double u[3],r2=.001,R2=0; for(int d=0;d<3;d++){u[d]=w[2*d+1]*p[3*j+d]-w[2*d];r2+=u[d]*u[d];R2+=w[2*d+1]*w[2*d+1]*h[d]*h[d];} double r=sqrt(r2),R=sqrt(R2)*(1+1e-12),z=-b+kk*r; f-=a*.5*erfc(-z*S2); for(int d=0;d<3;d++) g[d]-=a*kk*ph(z)/r*u[d]*w[2*d+1];
    double rl=max(sqrt(.001),r-R),zl=kk*rl-b,zh=kk*(r+R)-b; bool st=zl<=0&&zh>=0; double A=fabs(zl),B=fabs(zh),lo=st?0:min(A,B),hi=max(A,B); double F1=ph(lo),F2=(lo<=1&&hi>=1)?.24197072452:max(lo*ph(lo),hi*ph(hi)); cu+=.5*fabs(a)*kk*R2*max(F2*kk,F1/rl); }
    Vt[(size_t)j*nv+i]=f; for(int d=0;d<3;d++) Gt[((size_t)d*m+j)*nv+i]=g[d]; Ct[(size_t)j*nv+i]=cu*(1+1e-6)+1e-12; } }
// like gmax, but starts from a list of boxes (centre, half widths)
extern "C" double gmaxl(int ns,const int*T,const double*K,const double*c,int m,const double*P0,const double*H0,double best0,double tol,double floor_,int maxn,double*lb,double*arg,int*cnt){
  priority_queue<N> P; double best=best0; int n=0;
  auto bound=[&](N&x){ n++; double s=0,v=0; for(int a=0;a<ns;a++){ double f,g[3],H[6],cu,c3; const double*h=x.h; ev(T[a],K[a],c,x.p,h,f,g,H,cu,c3); double e1=fabs(g[0])*h[0]+fabs(g[1])*h[1]+fabs(g[2])*h[2]+cu, e2=up1(g[0],H[0],h[0])+up1(g[1],H[1],h[1])+up1(g[2],H[2],h[2])+fabs(H[3])*h[0]*h[1]+fabs(H[4])*h[0]*h[2]+fabs(H[5])*h[1]*h[2]+c3; v+=max(0.,f); s+=max(0.,f+min(e1,e2)); } x.ub=s; if(v>best){best=v;for(int d=0;d<3;d++)arg[d]=x.p[d];} };
  double top=0; for(int j=0;j<m;j++){ N x; for(int d=0;d<3;d++){x.p[d]=P0[3*j+d];x.h[d]=H0[3*j+d]*(1+1e-13);} bound(x); P.push(x); }
  while(!P.empty()){ N x=P.top(); top=x.ub; if(top<=max(best+tol,floor_)||n>=maxn) break; P.pop(); int d=0; for(int e=1;e<3;e++) if(x.h[e]>x.h[d]) d=e; N y=x,z=x; double hh=x.h[d]*.5; y.h[d]=z.h[d]=hh*(1+1e-13); y.p[d]=x.p[d]-hh; z.p[d]=x.p[d]+hh; bound(y);bound(z); y.ub=min(y.ub,x.ub); z.ub=min(z.ub,x.ub); P.push(y);P.push(z); }
  *lb=best; *cnt=n; return (P.empty()?0:P.top().ub)+1e-9; }
