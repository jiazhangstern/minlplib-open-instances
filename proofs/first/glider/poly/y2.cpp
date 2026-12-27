// y2: proves that no controls c_0,c_1,c_2 in [0,1.4] give y_1>=0, y_2>=0, vx_1>=0, vx_2>=0 for any step length HA<=h<=HB (independent of N>=3). Interval arithmetic, outward rounding.
//   s_0 = (2/h) v_0 + A(v_0,c_0),  s_{k-1} = (2/h) v_k - A(v_k,c_k)  (unique v_k),  s_k = (4/h) v_k - s_{k-1};   (2/h) y_1 = 2000/h + vy_0 + vy_1,  (2/h) y_2 = 2000/h + vy_0 + 2 vy_1 + vy_2
// no updraft at x_1, x_2 > 2500 m (below 1e-200 m/s; covered by the margin 1e-9).  usage: y2 HA HB [MAXBOXES] [C0MIN]   (C0MIN: only c_0 >= C0MIN)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cfenv>
#include <vector>
#include <queue>
#include <algorithm>
#include <map>
#include <array>
using namespace std;
struct I{ double a,b; I():a(0),b(0){} I(double l,double h):a(l),b(h){} };            // a = -lower, b = upper, always rounded upward
static inline I pt(double x){return I(-x,x);} static inline I iv(double l,double h){return I(-l,h);} static inline double lo(const I&x){return -x.a;} static inline double hi(const I&x){return x.b;}
static inline I operator+(const I&x,const I&y){return I(x.a+y.a,x.b+y.b);} static inline I operator-(const I&x,const I&y){return I(x.a+y.b,x.b+y.a);} static inline I operator-(const I&x){return I(x.b,x.a);}
static inline I operator*(const I&x,const I&y){ double xl=-x.a,xh=x.b,yl=-y.a,yh=y.b; return I(max(max(x.a*yl,x.a*yh),max((-xh)*yl,(-xh)*yh)),max(max(xl*yl,xl*yh),max(xh*yl,xh*yh)));}
static inline I inv(const I&x){ double l=lo(x),h=hi(x); if(!(l>0)){fprintf(stderr,"inv\n"); exit(2);} return I((-1.0)/h,1.0/l);}      // positive x
static inline I sqr(const I&x){ double l=lo(x),h=hi(x); if(l>=0) return I((-l)*l,h*h); if(h<=0) return I(h*(-h),l*l); return I(0,max(l*l,h*h)); }
static inline I sqrtI(const I&x){ double h=sqrt(max(0.,hi(x))),l=sqrt(max(0.,lo(x))); l=nextafter(nextafter(l,0),0); return iv(l,h);}
static inline double mag(const I&x){return max(fabs(x.a),fabs(x.b));} static inline I meet(const I&x,const I&y){ return I(min(x.a,y.a),min(x.b,y.b)); }
static inline I dec(double x){ return I(-nextafter(x,-1e300),nextafter(x,1e300)); }      // encloses the decimal constant
static I CD0,CD2,CL,GR,VX0,VY0,VYR;
// v_1 from s_0+(0,-g) = (p, q+...) : solution of |.|, monotone in the radius (same routine as gl11.cpp)
static double solvex(double rho,double D,double L,double Q,double x){ double A=D*D+L*L; if(!(x>0)) x=min(sqrt(rho)/Q,pow(rho/A,.25)); for(int i=0;i<60;i++){ double f=((A*x+2*D*Q)*x+Q*Q)*x*x-rho,d=((4*A*x+6*D*Q)*x+2*Q*Q)*x,y=x-f/d; if(fabs(y-x)<=1e-15*x){x=y;break;} x=y; } return x; }
static I phi(const I&x,const I&D,const I&L,const I&Q){ return sqr(x)*(sqr(D*x+Q)+sqr(L*x)); }
struct ImgU{ I v[2],d[4][2]; };
static bool imageu(const I&p,const I&q,const I&c,const I&u1,ImgU&o){ I r0=p,r1=q-GR,rho=sqr(r0)+sqr(r1),D=CD0+CD2*sqr(c),L=CL*c,Q=pt(2)*u1; if(!(lo(rho)>1e-6)) return false; double xb[2]; for(int up=0;up<2;up++){ double r=up?hi(rho):lo(rho),cc=up?lo(c):hi(c),qq=up?lo(Q):hi(Q); I C=pt(cc),Dc=CD0+CD2*sqr(C),Lc=CL*C,Qc=pt(qq); double x=solvex(r,hi(Dc),hi(Lc),qq,pow(r/(hi(Dc)*hi(Dc)+hi(Lc)*hi(Lc)),.25)); bool ok=false; for(double e=4e-15;e<1e-3&&!ok;e*=8){ double y=up?x*(1+e):-((-x)*(1-e)); I f=phi(pt(y),Dc,Lc,Qc); if(up?lo(f)>=r:hi(f)<=r){ xb[up]=y; ok=true; } } if(!ok) return false; }
  I x=iv(xb[0],xb[1]),A=D*x+Q,B=L*x,Mm=sqr(A)+sqr(B),Mi=inv(Mm),u=A*Mi,w=B*Mi; o.v[0]=r0*u-r1*w; o.v[1]=r1*u+r0*w; I Fx=inv(Mm+x*(A*D+B*L)),Dc=pt(2)*CD2*c,ix=inv(x); I xp[4]={r0*ix*Fx,r1*ix*Fx,-(sqr(x)*(A*Dc+B*CL)*Fx),-(pt(2)*A*x*Fx)};
  for(int i=0;i<4;i++){ I Ai=D*xp[i],Bi=L*xp[i]; if(i==2){Ai=Ai+Dc*x; Bi=Bi+CL*x;} if(i==3) Ai=Ai+pt(2); I n0=-(o.v[0]*Ai+o.v[1]*Bi),n1=-(o.v[1]*Ai-o.v[0]*Bi); if(i==0) n0=n0+pt(1); if(i==1) n1=n1+pt(1); o.d[i][0]=n0*u-n1*w; o.d[i][1]=n1*u+n0*w; } return true; }

struct Img{ I v[2],d[2][4]; bool der; };      // velocity and derivatives by c0,c1,c2,u
// velocity from the state (p,q) with derivatives; without derivatives if the force is near zero
static void step(const I&p,const I&q,const I dp[4],const I dq[4],bool der,const I&c,int ic,const I&u,Img&o){ ImgU m; if(imageu(p,q,c,u,m)){ o.v[0]=m.v[0]; o.v[1]=m.v[1]; o.der=der; if(der) for(int e=0;e<2;e++) for(int i=0;i<4;i++){ o.d[e][i]=m.d[0][e]*dp[i]+m.d[1][e]*dq[i]; if(i==ic) o.d[e][i]=o.d[e][i]+m.d[2][e]; if(i==3) o.d[e][i]=o.d[e][i]+m.d[3][e]; } return; }
  double r=hi(sqr(p)+sqr(q-GR)),t=2*lo(u); I C=pt(lo(c)),D=CD0+CD2*sqr(C),L=CL*C; double x=0; for(x=1e-9;x<1e4;x*=1.02){ if(lo(phi(pt(x),D,L,pt(t)))>r) break; } if(x>=1e4){ fprintf(stderr,"step\n"); exit(2);} o.v[0]=o.v[1]=iv(-x,x); o.der=false; }
struct Y{ I y1,y2,x1,x2,g[4][4]; bool der; };
static void eval(const I&c0,const I&c1,const I&c2,const I&u,Y&o){ const I r=sqrtI(sqr(VX0)+sqr(VYR)),D=CD0+CD2*sqr(c0),t2=pt(2)*u,p=-(CL*c0*r*VYR)-D*r*VX0+t2*VX0,q=CL*c0*r*VX0-D*r*VYR-GR+t2*VY0,z=pt(0); I dp[4]={-(CL*r*VYR)-pt(2)*CD2*c0*r*VX0,z,z,pt(2)*VX0},dq[4]={CL*r*VX0-pt(2)*CD2*c0*r*VYR,z,z,pt(2)*VY0}; Img a,b; step(p,q,dp,dq,true,c1,1,u,a); const I f=pt(4)*u,p1=f*a.v[0]-p,q1=f*a.v[1]-q; I ep[4],eq[4]; if(a.der) for(int i=0;i<4;i++){ ep[i]=f*a.d[0][i]-dp[i]; eq[i]=f*a.d[1][i]-dq[i]; if(i==3){ ep[i]=ep[i]+pt(4)*a.v[0]; eq[i]=eq[i]+pt(4)*a.v[1]; } } step(p1,q1,ep,eq,a.der,c2,2,u,b);
  const I s=pt(2000)*u+VY0; o.y1=s+a.v[1]; o.y2=s+pt(2)*a.v[1]+b.v[1]; o.x1=a.v[0]; o.x2=b.v[0]; o.der=a.der&&b.der; if(o.der) for(int i=0;i<4;i++){ I e=i==3?pt(2000):z; o.g[0][i]=e+a.d[1][i]; o.g[1][i]=e+pt(2)*a.d[1][i]+b.d[1][i]; o.g[2][i]=a.d[0][i]; o.g[3][i]=b.d[0][i]; } }
int main(int argc,char**argv){ fesetround(FE_UPWARD); if(argc<3) return 1; const double ha=atof(argv[1]),hb=atof(argv[2]); const long lim=argc>3?atol(argv[3]):2000000000; const double c0m=argc>4?atof(argv[4]):0; if(!(ha>=381&&hb>ha)) return 1; CD0=dec(.0026894); CD2=dec(.0055102642); CL=dec(.0791); GR=dec(9.81); VX0=dec(13.23); VY0=dec(-1.288); { double w0=2.5*(1-6.25)*exp(-6.25); VYR=iv(-(-(-1.288-w0)+1e-13),-1.288-w0+1e-13); }
  const double CM=1.4000000001,ua=lo(inv(pt(hb))),ub=hi(inv(pt(ha))),EPS=1e-9; struct B{ double l[4],u[4]; }; vector<B> st; for(int i=0;i<14;i++) for(int j=0;j<7;j++) for(int k=0;k<4;k++){ B b; double g[3]={14,7,4}; int n[3]={i,j,k}; for(int d=0;d<3;d++){ b.l[d]=CM*n[d]/g[d]; b.u[d]=n[d]+1==int(g[d])?CM:CM*(n[d]+1)/g[d]; } b.l[3]=ua; b.u[3]=ub; if(b.u[0]<c0m) continue; b.l[0]=max(b.l[0],c0m); st.push_back(b); } long cnt=0; const double sc[4]={1,1,1,400};
  while(st.size()){ B b=st.back(); st.pop_back(); if(++cnt>lim){ printf("NOT PROVED: box limit\n"); return 1; } I X[4]; double m[4],k[4]; for(int i=0;i<4;i++){ X[i]=iv(b.l[i],b.u[i]); m[i]=min(max(.5*(b.l[i]+b.u[i]),b.l[i]),b.u[i]); k[i]=(b.u[i]-b.l[i])*sc[i]; } Y v; eval(X[0],X[1],X[2],X[3],v); if(hi(v.y1)<-EPS||hi(v.y2)<-EPS||hi(v.x1)<-EPS||hi(v.x2)<-EPS) continue;
    Y c; eval(pt(m[0]),pt(m[1]),pt(m[2]),pt(m[3]),c); if(lo(c.y1)>=0&&lo(c.y2)>=0&&lo(c.x1)>=0&&lo(c.x2)>=0){ printf("NOT PROVED: admissible point c0 %.8f c1 %.8f c2 %.8f h %.8f  y1 %.3f y2 %.3f\n",m[0],m[1],m[2],1/m[3],lo(c.y1)/m[3]/2,lo(c.y2)/m[3]/2); return 1; }
    if(v.der){ static const double mu[7][2]={{1,0},{0,1},{1,1},{.5,1},{.25,1},{2,1},{4,1}}; bool dead=false; double best=1e300; for(int t=0;t<9&&!dead;t++){ I s,g[4]; if(t<7){ s=pt(mu[t][0])*c.y1+pt(mu[t][1])*c.y2; for(int i=0;i<4;i++) g[i]=pt(mu[t][0])*v.g[0][i]+pt(mu[t][1])*v.g[1][i]; } else { s=t==7?c.x1:c.x2; for(int i=0;i<4;i++) g[i]=v.g[t-5][i]; } double kk[4]; for(int i=0;i<4;i++){ s=s+g[i]*(X[i]-pt(m[i])); kk[i]=mag(g[i])*(b.u[i]-b.l[i]); } if(hi(s)<-EPS*8) dead=true; if(t>0&&t<7&&hi(s)<best){ best=hi(s); for(int i=0;i<4;i++) k[i]=kk[i]; } } if(dead) continue; }
    int d=0; for(int i=1;i<4;i++) if(k[i]>k[d]) d=i; double x=m[d]; if(!(x>b.l[d]&&x<b.u[d])){ printf("NOT PROVED: box too small\n"); return 1; } B l=b,w=b; l.u[d]=x; w.l[d]=x; st.push_back(l); st.push_back(w); }
  printf("PROVED: no trajectory with y_1>=0, y_2>=0, vx_1>=0, vx_2>=0 with c_0>=%g for any %.6f <= h <= %.6f (boxes %ld)\n",c0m,ha,hb,cnt); return 0; }
