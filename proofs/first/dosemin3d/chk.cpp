// second bound of  max_p sum_s max(0, K_s + sum_i c_i D_{s,i}(p))  over a box; own code, not shared with gmax.cpp.
// Interval mean value form: g(p) <= g(m) + sum_d H_d max|dg/dp_d (box)|, gradient enclosed term by term with intervals of r and of the coordinate factors,
// and signs kept (positive and negative contributions are added separately).  Plain scalar code; margin 1e-8 for rounding at the end.
#include <cmath>
#include <vector>
#include <queue>
#include <algorithm>
using std::max; using std::min;
struct T1{double a,b,k,c[3],s[3];};
static std::vector<double> q[2]; static std::vector<T1> tm[2]; static int n;
extern "C" void data(int nv,const double*A){ n=nv; for(int t=0;t<2;t++){q[t].clear();tm[t].clear(); for(int i=0;i<nv;i++){const double*r=A+38*i+19*t; q[t].push_back(r[0]); for(int m=0;m<2;m++){T1 x; x.a=r[1+3*m];x.b=r[2+3*m];x.k=r[3+3*m]; for(int d=0;d<3;d++){x.c[d]=r[7+6*m+2*d];x.s[d]=r[8+6*m+2*d];} tm[t].push_back(x);} } } }
static double nd(double z){return exp(-z*z/2)/sqrt(2*M_PI);}
static void range(int t,double K,const double*c,const double*m,const double*h,double&val,double&up){
  val=K; double L[3]={0,0,0},U[3]={0,0,0};
  for(int i=0;i<n;i++) if(c[i]!=0){ val+=c[i]*q[t][i]; for(int e=0;e<2;e++){ const T1&x=tm[t][2*i+e]; double r2=.001,l2=.001,u2=.001,ul[3],uh[3];
      for(int d=0;d<3;d++){ double u=x.s[d]*m[d]-x.c[d],w=x.s[d]*h[d]; r2+=u*u; ul[d]=u-w; uh[d]=u+w; double lo=max(0.,fabs(u)-w),hi=fabs(u)+w; l2+=lo*lo; u2+=hi*hi; }
      val-=c[i]*x.a*erfc((x.b-x.k*sqrt(r2))/sqrt(2.))/2;
      double rl=sqrt(l2),rh=sqrt(u2),zl=x.k*rl-x.b,zh=x.k*rh-x.b, pm=(zl<=0&&zh>=0)?nd(0):max(nd(zl),nd(zh)),pn=min(nd(zl),nd(zh));
      double A=x.a*x.k*pn/rh,B=x.a*x.k*pm/rl;      // range of a k phi(z)/r  (>= 0)
      if(x.a<0) std::swap(A,B);
      for(int d=0;d<3;d++){ double v[4]={A*ul[d],A*uh[d],B*ul[d],B*uh[d]}; double lo=*std::min_element(v,v+4)*x.s[d]*-c[i],hi=*std::max_element(v,v+4)*x.s[d]*-c[i]; if(lo>hi)std::swap(lo,hi); L[d]+=lo; U[d]+=hi; } } }
  up=val; for(int d=0;d<3;d++) up+=h[d]*max(fabs(L[d]),fabs(U[d])); }
struct B{double u,m[3],h[3]; bool operator<(const B&o)const{return u<o.u;}};
// proves  max <= goal  (returns 1), or gives up after mx boxes (0) or finds a point above the goal (-1)
extern "C" int below(int ns,const int*ty,const double*K,const double*c,const double*lo,const double*hi,double goal,int mx,int*cnt){
  std::vector<B> st; B r; for(int d=0;d<3;d++){r.m[d]=(lo[d]+hi[d])/2;r.h[d]=max(hi[d]-r.m[d],r.m[d]-lo[d])*(1+1e-12);} st.push_back(r); int k=0; goal-=1e-8;
  while(!st.empty()){ if(k>=mx){*cnt=k;return 0;} B x=st.back(); st.pop_back(); k++; double v=0,u=0; for(int s=0;s<ns;s++){double a,b; range(ty[s],K[s],c,x.m,x.h,a,b); v+=max(0.,a); u+=max(0.,b);} if(v>goal){*cnt=k;return -1;} if(u<=goal) continue;
    int d=0; for(int e=1;e<3;e++) if(x.h[e]>x.h[d]) d=e; B y=x,z=x; y.h[d]=z.h[d]=x.h[d]/2*(1+1e-12); y.m[d]-=x.h[d]/2; z.m[d]+=x.h[d]/2; st.push_back(y); st.push_back(z); }
  *cnt=k; return 1; }
