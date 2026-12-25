// Rigorous upper bounds of node functions by interval branch and bound (second order Taylor form).  Build: g++ -O2 -frounding-math -march=native -o chk chk.cpp -lpthread
// V(d,P,k) = S2(d+al*P) - S1(d) + ct*k - w'Qw,  w=(1,P,10(kP/(1.2-d)-P),(k-kc)/kw),  S1,S2 C^2 piecewise cubic (coefficient intervals)
// domain: 0<=d<=dm (dm=1.2), k0<=k<=k1, 0<=P<=f for d<=ds and 0<=P<=fF(1.2-d)/k for d>=ds, ds = upper bound of 1.2-k0 f/fF.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
#include <cfenv>
#include <string>
using namespace std;
struct I{ double a,b; I():a(0),b(0){} I(double l,double h):a(l),b(h){} };            // a = -lo, b = hi, rounding upward
static inline I pt(double x){return I(-x,x);} static inline I iv(double l,double h){return I(-l,h);}
static inline double lo(const I&x){return -x.a;} static inline double hi(const I&x){return x.b;}
static inline I operator+(const I&x,const I&y){return I(x.a+y.a,x.b+y.b);} static inline I operator-(const I&x,const I&y){return I(x.a+y.b,x.b+y.a);} static inline I operator-(const I&x){return I(x.b,x.a);}
static inline I operator*(const I&x,const I&y){ // products rounded up; -lo = max of -(products)
  double xl=-x.a,xh=x.b,yl=-y.a,yh=y.b; double h=max(max(xl*yl,xl*yh),max(xh*yl,xh*yh)); double m=max(max(x.a*yl,x.a*yh),max((-xh)*yl,(-xh)*yh)); return I(m,h);}
static inline I inv(const I&x){ // positive x only
  double l=lo(x),h=hi(x); if(!(l>0)) {fprintf(stderr,"inv\n"); exit(2);} return I(-1.0/h>0?0:(-1.0)/h,1.0/l);}
static inline I hull(const I&x,const I&y){return I(max(x.a,y.a),max(x.b,y.b));}
static inline double mag(const I&x){return max(fabs(x.a),fabs(x.b));}
// second order forward differentiation in 3 variables
struct T2{ I v; I g[3]; I h[6]; }; static const int HI_[3][3]={{0,1,2},{1,3,4},{2,4,5}};
static T2 cst(I c){T2 r; r.v=c; for(int i=0;i<3;i++) r.g[i]=pt(0); for(int i=0;i<6;i++) r.h[i]=pt(0); return r;}
static T2 var(I x,int i){T2 r=cst(x); r.g[i]=pt(1); return r;}
static T2 operator+(const T2&x,const T2&y){T2 r; r.v=x.v+y.v; for(int i=0;i<3;i++) r.g[i]=x.g[i]+y.g[i]; for(int i=0;i<6;i++) r.h[i]=x.h[i]+y.h[i]; return r;}
static T2 operator-(const T2&x,const T2&y){T2 r; r.v=x.v-y.v; for(int i=0;i<3;i++) r.g[i]=x.g[i]-y.g[i]; for(int i=0;i<6;i++) r.h[i]=x.h[i]-y.h[i]; return r;}
static T2 sc(const I&c,const T2&x){T2 r; r.v=c*x.v; for(int i=0;i<3;i++) r.g[i]=c*x.g[i]; for(int i=0;i<6;i++) r.h[i]=c*x.h[i]; return r;}
static T2 operator*(const T2&x,const T2&y){T2 r; r.v=x.v*y.v; for(int i=0;i<3;i++) r.g[i]=x.g[i]*y.v+x.v*y.g[i]; int q=0; for(int i=0;i<3;i++) for(int j=i;j<3;j++,q++) r.h[q]=x.h[q]*y.v+x.v*y.h[q]+x.g[i]*y.g[j]+x.g[j]*y.g[i]; return r;}
static T2 comp(const T2&x,const I&f0,const I&f1,const I&f2){T2 r; r.v=f0; for(int i=0;i<3;i++) r.g[i]=f1*x.g[i]; int q=0; for(int i=0;i<3;i++) for(int j=i;j<3;j++,q++) r.h[q]=f1*x.h[q]+f2*(x.g[i]*x.g[j]); return r;}
static T2 rec(const T2&x){I r=inv(x.v); return comp(x,r,-(r*r),pt(2)*(r*r*r));}
struct Sp{ int m; const double*kn; const I*c; }; // c[4*j+q], q=0 cubic.. 3 constant, u=x-kn[j]
static void sp3(const Sp&s,const I&x,I&f0,I&f1,I&f2){ // enclosures of S,S',S'' on x (the last piece is continued)
  bool first=true; for(int j=0;j<s.m;j++){ double l=j?s.kn[j]:-1e300,h=j<s.m-1?s.kn[j+1]:1e300; if(hi(x)<l||lo(x)>h) continue; I X=iv(max(lo(x),l),min(hi(x),h)); I u=X-pt(s.kn[j]); const I*c=s.c+4*j;
    I a=((c[0]*u+c[1])*u+c[2])*u+c[3], b=(pt(3)*c[0]*u+pt(2)*c[1])*u+c[2], d=pt(6)*c[0]*u+pt(2)*c[1]; if(first){f0=a;f1=b;f2=d;first=false;} else {f0=hull(f0,a);f1=hull(f1,b);f2=hull(f2,d);} } }
struct Prob{ Sp s1,s2; double Q[4][4]; double k0,k1; int last; };
static double Fc,FF1,FF0,DM; static I AL,CT,FI,FFI;   // f, fF as intervals
static T2 eval(const Prob&p,int chart,const I x[3]){ T2 d=var(x[0],0),u=var(x[1],1),k=var(x[2],2); 
  static const I c12=I(-1.1999999999999999556,1.2000000000000001776); T2 P,F; if(chart==0){T2 r=rec(cst(c12)-d); P=sc(FI,u); F=sc(pt(10),P*(k*r)-P);} else {P=sc(FFI,u)*((cst(c12)-d)*rec(k)); F=sc(pt(10),sc(FFI,u)-P);}
  I kc=pt(.5)*(pt(p.k0)+pt(p.k1)), kw=pt(.5)*(pt(p.k1)-pt(p.k0)); T2 h=sc(inv(kw),k-cst(kc)); T2 z=d; if(!p.last) z=d+sc(AL,P); I a,b,c; sp3(p.s2,z.v,a,b,c); T2 R=comp(z,a,b,c); sp3(p.s1,d.v,a,b,c); R=R-comp(d,a,b,c); if(p.last) R=R+sc(CT,k);
  auto q=[&](int i,int j){return pt(i==j?p.Q[i][j]:2*p.Q[i][j]);};
  T2 l1=cst(q(0,1))+sc(q(1,1),P)+sc(q(1,2),F)+sc(q(1,3),h), l2=cst(q(0,2))+sc(q(2,2),F)+sc(q(2,3),h), l3=cst(q(0,3))+sc(q(3,3),h); R=R-cst(q(0,0))-P*l1-F*l2-h*l3; return R; }
struct Box{ double l[3],h[3]; };
static const int GI[3]={0,3,5};
// returns upper bound v (>= sup), low = best value seen (upper rounded)
static bool solve(const Prob&p,double tol,double&best,long&cnt,long maxn){ double ds=hi(pt(1.2000000000000002)-pt(p.k0)*(FI*inv(FFI))); // upper bound of the switch point
  vector<Box> st; Box b; b.l[1]=0; b.h[1]=1; b.l[2]=p.k0; b.h[2]=p.k1; if(ds>0){b.l[0]=0; b.h[0]=min(ds,DM); st.push_back(b);} size_t n0=st.size(); 
  best=-1e300; cnt=0; for(int chart=0;chart<2;chart++){ if(chart==1){ st.clear(); if(ds>=DM) break; double x=-( (-1.1999999999999999556) + p.k0*(hi(FI)/lo(FFI)) ); // lower bound of the switch point (rounded up inside -(...))
        b.l[0]=max(0.,x); b.h[0]=DM; st.push_back(b);} else if(!n0) continue;
    for(int g=0;g<3;g++) for(int e=0;e<3;e++) for(int s=0;s<3;s++) { Box&r=st[0]; I c[3]={pt(r.l[0]+(r.h[0]-r.l[0])*(g*.5>1?1:g*.5)),pt(e*.5),pt(p.k0+(p.k1-p.k0)*s*.5)}; if(hi(c[0])>r.h[0]) c[0]=pt(r.h[0]); if(hi(c[2])>p.k1) c[2]=pt(p.k1); best=max(best,hi(eval(p,chart,c).v)); }
    while(!st.empty()){ Box r=st.back(); st.pop_back(); if(++cnt>maxn) return false; I X[3],c[3]; double rad[3]; for(int i=0;i<3;i++){X[i]=iv(r.l[i],r.h[i]); double m=.5*(r.l[i]+r.h[i]); if(m>r.h[i]) m=r.h[i]; c[i]=pt(m); rad[i]=max(r.h[i]-m,m-r.l[i]);}
      T2 A=eval(p,chart,X); if(hi(A.v)<=best+tol) continue; T2 C=eval(p,chart,c); best=max(best,hi(C.v)); double ub=hi(C.v); double con[3];
      for(int i=0;i<3;i++){ double g=mag(C.g[i]),H=.5*hi(A.h[GI[i]]),R=rad[i]; double t; if(lo(A.g[i])>=0||hi(A.g[i])<=0) t=g*R+max(H,0.)*R*R; else t=g*R+max(H,0.)*R*R; if(H<0){ double w=(-H); // max of g x - w x^2 on [0,R] <= min(gR - wR^2 if vertex outside, g^2/(4w))
            double q=g*g/(4*w)*(1+1e-14); if(g<2*w*R) t=min(t,q); else t=min(t,g*R-0.0+(H*R)*R); }
          con[i]=t; ub+=t; }
      for(int i=0;i<3;i++) for(int j=i+1;j<3;j++){ double t=mag(A.h[HI_[i][j]])*rad[i]*rad[j]; ub+=t; con[i]+=.5*t; con[j]+=.5*t; }
      if(ub<=best+tol) continue;
      int s=0; for(int i=0;i<3;i++){ con[i]=mag(C.g[i])*rad[i]+.5*mag(A.h[GI[i]])*rad[i]*rad[i]; for(int j=0;j<3;j++) if(j!=i) con[i]+=.5*mag(A.h[HI_[i][j]])*rad[i]*rad[j]; } for(int i=1;i<3;i++) if(con[i]>con[s]) s=i;
      // monotone in a variable: keep only the face
      bool cut=false; for(int i=0;i<3;i++) if(r.h[i]>r.l[i]){ if(lo(A.g[i])>0){r.l[i]=r.h[i];cut=true;} else if(hi(A.g[i])<0){r.h[i]=r.l[i];cut=true;} } if(cut){st.push_back(r);continue;}
      double m=.5*(r.l[s]+r.h[s]); if(m<=r.l[s]||m>=r.h[s]) return false; Box q=r; q.h[s]=m; r.l[s]=m; st.push_back(q); st.push_back(r); } }
  return true; }
int main(int ac,char**av){ // chk FILE OUT TOL THREADS
  FILE*f=fopen(av[1],"rb"); double tol=atof(av[3]); int nt=atoi(av[4]); auto rd=[&](void*p,size_t s,size_t n){ if(fread(p,s,n,f)!=n){fprintf(stderr,"read\n");exit(2);} }; int hd[4]; rd(hd,4,4); int ne=hd[0],n=hd[1],nblk=hd[2],m=hd[3]; vector<double> kn(m+1); rd(kn.data(),8,m+1); double g[10]; rd(g,8,10); DM=g[0]; AL=iv(g[1],g[2]); CT=iv(g[3],g[4]); FI=iv(g[5],g[6]); FFI=iv(g[7],g[8]);
  vector<double> cb((size_t)nblk*n*m*4*2); rd(cb.data(),8,cb.size()); vector<I> C((size_t)nblk*n*m*4); for(size_t i=0;i<C.size();i++) C[i]=iv(cb[2*i],cb[2*i+1]); vector<int> ei(3*ne); rd(ei.data(),4,3*ne); vector<double> ek(2*ne); rd(ek.data(),8,2*ne); vector<double> Q((size_t)ne*n*16); rd(Q.data(),8,Q.size()); fclose(f);
  vector<double> out((size_t)ne*n); vector<long> cn((size_t)ne*n); atomic<int> nx(0),bad(0); vector<thread> th;
  for(int w=0;w<nt;w++) th.emplace_back([&]{ fesetround(FE_UPWARD); int J; while((J=nx++)<ne*n){ int e=J/n,i=J%n; Prob p; p.s1={m,kn.data(),&C[((size_t)ei[3*e+1]*n+i)*m*4]}; p.s2={m,kn.data(),&C[((size_t)ei[3*e+2]*n+i)*m*4]}; p.last=ei[3*e]; p.k0=ek[2*e]; p.k1=ek[2*e+1]; for(int a=0;a<4;a++) for(int b=0;b<4;b++) p.Q[a][b]=Q[((size_t)e*n+i)*16+4*a+b]; double best; long c; if(!solve(p,tol,best,c,200000000L)) bad++; out[J]=best+tol; cn[J]=c; } });
  for(auto&t:th) t.join(); FILE*o=fopen(av[2],"wb"); fwrite(out.data(),8,out.size(),o); fclose(o); double mc=0,sc=0; for(long c:cn){mc=max(mc,(double)c);sc+=c;} printf("functions %d boxes %.3g largest %.3g unfinished %d\n",ne*n,sc,mc,(int)bad); return bad?1:0; }
