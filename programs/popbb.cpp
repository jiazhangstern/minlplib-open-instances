// popbb N J T datafile maxsec threads : proves  min over exit rates k1..kJ in [0,inf) of sum_{j<=J} 1e-3*dist^2(data_j, cone of the chain curves) >= T
// u=k/(1+k); curve(i->j) = (-1)^p [u_i..u_j] psi_p,t , psi_p,t(u)=(1-u)^(p-1) F_t(u) (p>=1), F_t (p=0); F_t=R^a*(Rh?) rational and smooth on [0,1]
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>
using namespace std; typedef vector<double> V; const int NT=21,GR=512,Q=16,LV=10,PM=8; int N,J; double T,z0,dat[NT][8],nd[8]; static vector<float> tab; bool dbg=false; int ea[NT],eh[NT];
const int NQ=10; vector<double> sp[LV]; double gb_[GR+1]; int nq_;
static void mul(const double*a,const double*b,double*c){ double r[Q]; for(int i=0;i<Q;i++){ r[i]=0; for(int j=0;j<=i;j++) r[i]+=a[j]*b[i-j]; } for(int i=0;i<Q;i++) c[i]=r[i]; }
static void quo(const double*a,const double*b,double*c){ double r[Q]; for(int i=0;i<Q;i++){ double s=a[i]; for(int j=1;j<=i;j++) s-=b[j]*r[i-j]; r[i]=s/b[0]; } for(int i=0;i<Q;i++) c[i]=r[i]; }
inline size_t off(int p,int q,int t){ return (((size_t)p*NQ+q)*NT+t)*GR; }
void tables(){ // sup |psi^(q)|/q! on every grid cell, from the Taylor series at the middle, |tail| estimated by a geometric term
  gb_[0]=0; gb_[GR]=1; for(int g=1;g<GR;g++){ double k=exp(-9.+(26.)*(g-1)/(GR-2)); gb_[g]=k/(1+k); } for(int l=0;l<LV;l++) sp[l].assign((size_t)J*NQ*NT*GR,0);
  for(int g=0;g<GR;g++){ double u=.5*(gb_[g]+gb_[g+1]),w=.5*(gb_[g+1]-gb_[g]); double a1[Q]={0},b1[Q]={0}; a1[0]=1-u;a1[1]=-1; b1[0]=u;b1[1]=1; double aa[Q],ab[Q],bb[Q],nu[Q],de[Q],nh[Q],R[Q],H[Q]; mul(a1,a1,aa);mul(a1,b1,ab);mul(b1,b1,bb);
    for(int i=0;i<Q;i++){ nu[i]=12*aa[i]-6*z0*ab[i]+z0*z0*bb[i]; de[i]=12*aa[i]+6*z0*ab[i]+z0*z0*bb[i]; nh[i]=12*aa[i]-.5*z0*z0*bb[i]; } quo(nu,de,R); quo(nh,de,H); double pw[Q]={1}; int e=0;
    for(int t=0;t<NT;t++){ while(e<ea[t]){ mul(pw,R,pw); e++; } double f[Q]; for(int i=0;i<Q;i++) f[i]=pw[i]; if(eh[t]) mul(f,H,f);
      for(int p=0;p<J;p++){ if(p>=2) mul(f,a1,f); for(int q=0;q<=p+2;q++){ double s=0,pn=1,bin=1,last=0; for(int r=q;r<Q;r++){ last=fabs(f[r])*bin*pn; s+=last; pn*=w; bin*=double(r+1)/(r+1-q); } sp[0][off(p,q,t)+g]=(s+2*last)*(1+1e-9); } } } }
  for(int p=0;p<J;p++) for(int q=0;q<=p+2;q++) for(int t=0;t<NT;t++){ size_t o=off(p,q,t); for(int l=1;l<LV;l++) for(int g=0;g+(1<<l)<=GR;g++) sp[l][o+g]=max(sp[l-1][o+g],sp[l-1][o+g+(1<<(l-1))]); } }
inline int cell(double u){ int g=int(upper_bound(gb_,gb_+GR+1,u)-gb_)-1; return max(0,min(GR-1,g)); }
// divided differences [u_0..u_m] (F_t*(1-u)^(e)) for all t, by lower bidiagonal matrix functions, m+1<=9
// running error analysis: value v, guaranteed |exact - v| <= e
const double UR=2.3e-16; struct W{ double v,e; }; 
inline W operator+(W a,W b){ double v=a.v+b.v; return W{v,a.e+b.e+UR*fabs(v)}; } inline W operator-(W a,W b){ double v=a.v-b.v; return W{v,a.e+b.e+UR*fabs(v)}; }
inline W operator*(W a,W b){ double v=a.v*b.v; return W{v,(fabs(a.v)*b.e+fabs(b.v)*a.e+a.e*b.e)*(1+1e-14)+UR*fabs(v)+1e-300}; }
inline W operator/(W a,W b){ double v=a.v/b.v,m=fabs(b.v)-b.e; if(m<=0) return W{0,1e200}; return W{v,(a.e+fabs(v)*b.e)/m*(1+1e-14)+UR*fabs(v)+1e-300}; }
// double-double with running error
const double U2=1e-30; struct D2{ double v,l,e; };
inline double ts(double a,double b,double&r){ double s=a+b,z=s-a; r=(a-(s-z))+(b-z); return s; }
inline D2 addD(D2 a,D2 b,double sg){ b.v*=sg; b.l*=sg; double r,r2,h=ts(a.v,b.v,r),l=ts(a.l,b.l,r2); r+=l; double x=h+r; r=r-(x-h); r+=r2; double y=x+r,q=r-(y-x); return D2{y,q,(a.e+b.e)*(1+1e-14)+U2*(fabs(a.v)+fabs(b.v))}; }
inline D2 operator+(D2 a,D2 b){ return addD(a,b,1); } inline D2 operator-(D2 a,D2 b){ return addD(a,b,-1); }
inline D2 operator*(D2 a,D2 b){ double p=a.v*b.v,r=fma(a.v,b.v,-p); r+=a.v*b.l+a.l*b.v; double y=p+r,q=r-(y-p); return D2{y,q,(fabs(a.v)*b.e+fabs(b.v)*a.e+a.e*b.e)*(1+1e-14)+U2*fabs(p)+1e-300}; }
inline D2 operator/(D2 a,D2 b){ double m=fabs(b.v)*(1-1e-15)-b.e; if(m<=0) return D2{0,0,1e200}; D2 A{a.v,a.l,0},B{b.v,b.l,0}; double q1=a.v/b.v; D2 r=A-B*D2{q1,0,0}; double q2=r.v/b.v; r=r-B*D2{q2,0,0}; double q3=r.v/b.v; D2 q=D2{q1,0,0}+D2{q2,0,0}; q=q+D2{q3,0,0}; double v=fabs(q.v); return D2{q.v,q.l,(a.e+v*b.e)/m*(1+1e-14)+8*U2*v+1e-300}; }
template<class W> inline W mk(double x); template<> inline W mk<W>(double x){ return W{x,0}; } template<> inline D2 mk<D2>(double x){ return D2{x,0,0}; }
template<class W> inline W z0T(); template<> inline W z0T<W>(){ return W{z0,z0*1.2e-16}; } template<> inline D2 z0T<D2>(){ return D2{10,0,0}/D2{(double)N,0,0}; }
inline double errT(W o){ return o.e; } inline double errT(D2 o){ return o.e+fabs(o.l)+1e-16*fabs(o.v); }
template<class W> struct MX{ int n; W a[9][9]; };
template<class W> static void mm(const MX<W>&A,const MX<W>&B,MX<W>&C){ typedef MX<W> Mx; Mx R; R.n=A.n; for(int i=0;i<A.n;i++) for(int j=0;j<=i;j++){ W s=mk<W>(0); for(int k=j;k<=i;k++) s=s+A.a[i][k]*B.a[k][j]; R.a[i][j]=s; } C=R; }
template<class W> static void inv(const MX<W>&A,MX<W>&C){ typedef MX<W> Mx; Mx R; R.n=A.n; for(int j=0;j<A.n;j++){ R.a[j][j]=mk<W>(1)/A.a[j][j]; for(int i=j+1;i<A.n;i++){ W s=mk<W>(0); for(int k=j;k<i;k++) s=s+A.a[i][k]*R.a[k][j]; R.a[i][j]=(mk<W>(0)-s)/A.a[i][i]; } } C=R; }
template<class W> void ddT(const double*u,int m,int e,double*out,double*oe){ typedef MX<W> Mx; Mx U,I,X,Y,Z; int n=m+1; W z=z0T<W>(),c12=mk<W>(12),z6=mk<W>(6)*z,zz=z*z,hz=mk<W>(.5)*zz; U.n=n; for(int i=0;i<n;i++) for(int j=0;j<=i;j++) U.a[i][j]=mk<W>((i==j)?u[i]:(i==j+1?1.:0.)); I.n=n; for(int i=0;i<n;i++) for(int j=0;j<=i;j++) I.a[i][j]=mk<W>((i==j)?1.:0.)-U.a[i][j];
  mm(I,I,X); mm(I,U,Y); mm(U,U,Z); Mx nu,de,nh; nu.n=de.n=nh.n=n; for(int i=0;i<n;i++) for(int j=0;j<=i;j++){ W a=c12*X.a[i][j],b=z6*Y.a[i][j],q=zz*Z.a[i][j]; nu.a[i][j]=a-b+q; de.a[i][j]=a+b+q; nh.a[i][j]=a-hz*Z.a[i][j]; }
  Mx di,R,H; inv(de,di); mm(nu,di,R); mm(nh,di,H); Mx P; P.n=n; for(int i=0;i<n;i++) for(int j=0;j<=i;j++) P.a[i][j]=mk<W>(i==j); for(int k=0;k<e;k++) mm(P,I,P);
  W c[9]; for(int i=0;i<n;i++) c[i]=P.a[i][0]; int pw=0; Mx S=R; int st=N/20; if(N%20==0){ Mx Q_=R; for(int k=1;k<st;k++) mm(Q_,R,Q_); S=Q_; }
  for(int t=0;t<NT;t++){ while(pw<ea[t]){ const Mx&V_=(N%20==0)?S:R; W r[9]; for(int i=0;i<n;i++){ r[i]=mk<W>(0); for(int k=0;k<=i;k++) r[i]=r[i]+V_.a[i][k]*c[k]; } for(int i=0;i<n;i++) c[i]=r[i]; pw+=(N%20==0)?st:1; }
    W o; if(eh[t]){ o=mk<W>(0); for(int k=0;k<n;k++) o=o+H.a[n-1][k]*c[k]; } else o=c[n-1]; out[t]=o.v; oe[t]=errT(o); if(!(fabs(o.v)<1e150)||!(o.e<1e150)){ out[t]=0; oe[t]=1e150; } } }
long nfall=0; void dd(const double*u,int m,int e,double*out,double*oe){ ddT<W>(u,m,e,out,oe); double a=0,b=0; for(int t=0;t<NT;t++){ a=max(a,fabs(out[t])); b=max(b,oe[t]); } if(b>1e-7*a){ ddT<D2>(u,m,e,out,oe); nfall++; } }
// lower bound of stage j (0-based) on box; also centre value
double stage(int j,const double*lo,const double*hi,double*cv,double*cu=0){ int n=j+1; double c[8],d[8]; for(int l=0;l<n;l++){ c[l]=.5*(lo[l]+hi[l]); d[l]=.5*(hi[l]-lo[l]); } double B[8][NT],G[8][8][NT],r2[8][NT],eB[8][NT],eG[8][8][NT]; const double*dt=0; double Dv[NT]; for(int t=0;t<NT;t++) Dv[t]=dat[t][j];
  for(int i=0;i<n;i++){ int p=j-i,e=p>=2?p-1:0; double sg=p%2?-1:1,u[9]; for(int l=0;l<=p;l++) u[l]=c[i+l]; dd(u,p,e,B[i],eB[i]); for(int t=0;t<NT;t++) B[i][t]*=sg; for(int l=i;l<=j;l++){ u[p+1]=c[l]; dd(u,p+1,e,G[i][l],eG[i][l]); }
    for(int t=0;t<NT;t++){ r2[i][t]=eB[i][t]; for(int l=i;l<=j;l++) r2[i][t]+=d[l]*(eG[i][l][t]+1e-14*fabs(G[i][l][t])); } for(int l=i;l<=j;l++) for(int l2=l;l2<=j;l2++){ double w=d[l]*d[l2]; if(w==0) continue; int id[10],m=0; for(int q=i;q<=j;q++) id[m++]=q; id[m++]=l; id[m++]=l2; sort(id,id+m,[&](int x,int y){ return c[x]<c[y]||(c[x]==c[y]&&x<y); });
      static thread_local double Tb[10][10][NT]; for(int len=0;len<m;len++) for(int x=0;x+len<m;x++){ int y=x+len; double a=1,b=0; for(int q=x;q<=y;q++){ a=min(a,lo[id[q]]); b=max(b,hi[id[q]]); } int ga=cell(a),gc=cell(b); int lv=31-__builtin_clz(gc-ga+1); const double*S1=&sp[lv][off(p,len,0)]; double gap=lo[id[y]]-hi[id[x]]; int g2=gc+1-(1<<lv);
        if(len&&gap>0){ double ig=1/gap; for(int t=0;t<NT;t++){ double hg=max(S1[t*GR+ga],S1[t*GR+g2]); Tb[x][y][t]=min(hg,(Tb[x+1][y][t]+Tb[x][y-1][t])*ig); } } else for(int t=0;t<NT;t++) Tb[x][y][t]=max(S1[t*GR+ga],S1[t*GR+g2]); }
      for(int t=0;t<NT;t++) r2[i][t]+=w*Tb[0][m-1][t]; } }
  double M[8]; for(int i=0;i<n;i++){ M[i]=dat[0][i]+sqrt(1000*T)*(1+1e-9); if(i<j){ for(int l=i;l<j;l++) M[i]*=hi[l]; M[i]*=1-lo[j]; } M[i]*=1+1e-12; }
  double nb[8],Gm[8][8],bv[8],x[8]; for(int i=0;i<n;i++){ double s=0; for(int t=0;t<NT;t++) s+=B[i][t]*B[i][t]; nb[i]=sqrt(max(s,1e-300)); } for(int i=0;i<n;i++){ for(int k=0;k<n;k++){ double s=0; for(int t=0;t<NT;t++) s+=B[i][t]*B[k][t]; Gm[i][k]=s/nb[i]/nb[k]; } double s=0; for(int t=0;t<NT;t++) s+=B[i][t]*Dv[t]; bv[i]=s/nb[i]; x[i]=0; }
  // least squares with 0<=x<=M, active-set method on the normalised Gram matrix (the result is only a guess for the certificate)
  double bx[8]={0}; bool up[8]={0}; { double ub[8]; int st_[8]; double nD=0; for(int t=0;t<NT;t++) nD+=Dv[t]*Dv[t]; nD=sqrt(nD); for(int i=0;i<n;i++){ ub[i]=M[i]*nb[i]; st_[i]=0; }
    int last=-1; for(int rd=0;rd<60;rd++){ int wi=-1; double wr=1e-12*nD; for(int i=0;i<n;i++) if(st_[i]!=1&&i!=last){ double g=bv[i]; for(int q=0;q<n;q++) g-=Gm[i][q]*bx[q]; if(st_[i]==2) g=-g; if(g>wr){ wr=g; wi=i; } } if(wi<0) break; st_[wi]=1; last=-1;
      for(int in=0;in<20;in++){ int id[8],k=0; for(int i=0;i<n;i++) if(st_[i]==1) id[k++]=i; if(!k) break; double A[8][9]; for(int i=0;i<k;i++){ for(int q=0;q<k;q++) A[i][q]=Gm[id[i]][id[q]]+(i==q?1e-14:0); double r=bv[id[i]]; for(int q=0;q<n;q++) if(st_[q]!=1) r-=Gm[id[i]][q]*bx[q]; A[i][k]=r; }
        bool g=true; for(int i=0;i<k&&g;i++){ int pv=i; for(int q=i+1;q<k;q++) if(fabs(A[q][i])>fabs(A[pv][i])) pv=q; if(fabs(A[pv][i])<1e-15){ g=false; break; } if(pv!=i) for(int q=0;q<=k;q++) swap(A[i][q],A[pv][q]); for(int q=0;q<k;q++) if(q!=i){ double f=A[q][i]/A[i][i]; for(int w=i;w<=k;w++) A[q][w]-=f*A[i][w]; } }
        if(!g){ st_[wi]=bx[wi]>.5*ub[wi]?2:0; last=wi; break; } double al=1; int bi=-1,bs=0; for(int i=0;i<k;i++){ double y=A[i][k]/A[i][i],x0=bx[id[i]]; A[i][k]=y; if(y<0){ double z=x0/(x0-y); if(z<al){ al=z; bi=id[i]; bs=0; } } else if(y>ub[id[i]]){ double z=(ub[id[i]]-x0)/(y-x0); if(z<al){ al=z; bi=id[i]; bs=2; } } }
        for(int i=0;i<k;i++) bx[id[i]]+=al*(A[i][k]-bx[id[i]]); if(bi<0) break; st_[bi]=bs; bx[bi]=bs==2?ub[bi]:0; if(bi==wi&&al<=1e-15){ last=wi; } } }
    for(int i=0;i<n;i++){ bx[i]=min(max(bx[i],0.),ub[i]); up[i]=st_[i]==2; } }
  double v[NT],vv=0,Dvv=0,DD=0; for(int t=0;t<NT;t++){ double s=Dv[t]; for(int i=0;i<n;i++) s-=bx[i]*B[i][t]/nb[i]; v[t]=s; vv+=s*s; DD+=Dv[t]*Dv[t]; } *cv=1e-3*vv; if(cu){ double q=0; for(int t=0;t<NT;t++){ double z=fabs(v[t])+1e-11*Dv[t]; for(int i=0;i<n;i++) z+=bx[i]*(eB[i][t]+1e-14*fabs(B[i][t]))/nb[i]; q+=z*z; } *cu=1e-3*q; }
  // certificate: any w with sup_box curve_i.w <= 0 for all i gives dist >= D.w/|w|
  auto sup_=[&](int i,const double*w){ double h=0; for(int t=0;t<NT;t++) h+=B[i][t]*w[t]+fabs(w[t])*r2[i][t]; for(int l=i;l<=j;l++){ double s=0; for(int t=0;t<NT;t++) s+=G[i][l][t]*w[t]; h+=fabs(s)*d[l]; } double q=0; for(int t=0;t<NT;t++) q+=w[t]*w[t]; return h+1e-11*nb[i]*sqrt(q); };
  // for ANY w: |D - sum x_i curve_i| >= (D.w - sum M_i max(0, sup curve_i.w))/|w|  because 0<=x_i<=M_i
  auto val=[&](const double*w,double*h){ double s=0,q=0; for(int t=0;t<NT;t++){ s+=w[t]*Dv[t]; q+=w[t]*w[t]; } s-=1e-13*sqrt(q*DD); for(int i=0;i<n;i++){ h[i]=sup_(i,w); if(h[i]>0) s-=M[i]*h[i]*(1+1e-12); } return (s<=0||q<=0)?0.:1e-3*s*s/q*(1-1e-9); };
  double h[8],best=val(v,h),w[NT],rq[8]={0}; if(dbg) { printf("start %.3f centre %.3f\n",best,*cv); for(int i=0;i<n;i++) printf("  x %.4g of %.4g up %d h %.3g nb %.3g\n",bx[i]/nb[i],M[i],up[i],h[i],nb[i]); } double h0[8]; for(int i=0;i<n;i++) h0[i]=h[i];
  for(int md=0;md<2;md++){ bool act[8]; int na=0; for(int i=0;i<n;i++){ act[i]=!up[i]&&(md==0||M[i]*max(0.,h0[i])>1e-4*vv); if(act[i]) na++; rq[i]=0; } if(!na) continue; for(int t=0;t<NT;t++) w[t]=v[t]; for(int i=0;i<n;i++) h[i]=h0[i];
    for(int it=0;it<4;it++){ for(int i=0;i<n;i++){ double z=0; for(int t=0;t<NT;t++) z+=B[i][t]*w[t]; rq[i]=max(rq[i],1.03*(h[i]-z)+1e-9*nb[i]*sqrt(vv)); }
      double rh[8]; for(int i=0;i<n;i++){ double z=0; for(int t=0;t<NT;t++) z+=B[i][t]*v[t]; rh[i]=(rq[i]+z)/nb[i]; } double bq=-1,bw[NT];
      for(int ms=0;ms<(1<<n);ms++){ int id[8],k=0; bool g=true; for(int i=0;i<n;i++) if(ms>>i&1){ id[k++]=i; if(!act[i]) g=false; } if(!g) continue; double A[8][9],y[8]={0}; for(int i=0;i<k;i++){ for(int q=0;q<k;q++) A[i][q]=Gm[id[i]][id[q]]; A[i][k]=rh[id[i]]; } for(int i=0;i<k&&g;i++){ int pv=i; for(int q=i+1;q<k;q++) if(fabs(A[q][i])>fabs(A[pv][i])) pv=q; if(fabs(A[pv][i])<1e-13){ g=false; break; } if(pv!=i) for(int q=0;q<=k;q++) swap(A[i][q],A[pv][q]); for(int q=0;q<k;q++) if(q!=i){ double f=A[q][i]/A[i][i]; for(int e=i;e<=k;e++) A[q][e]-=f*A[i][e]; } } if(!g) continue;
        for(int i=0;i<k&&g;i++){ y[id[i]]=A[i][k]/A[i][i]; if(y[id[i]]<0) g=false; } if(!g) continue; for(int i=0;i<n&&g;i++) if(act[i]){ double z=-rh[i]; for(int q=0;q<n;q++) z+=Gm[i][q]*y[q]; if(z<-1e-10*sqrt(vv)-.02*rq[i]/nb[i]) g=false; } if(!g) continue; double W2[NT],a=0,c2=0; for(int t=0;t<NT;t++){ double z=v[t]; for(int i=0;i<n;i++) z-=y[i]*B[i][t]/nb[i]; W2[t]=z; a+=z*Dv[t]; c2+=z*z; } double f=a>0&&c2>0?a*a/c2:0; if(f>bq){ bq=f; for(int t=0;t<NT;t++) bw[t]=W2[t]; } }
      if(bq<=0) break; for(int t=0;t<NT;t++) w[t]=bw[t]; double f=val(w,h); if(dbg) printf("mode %d it %d %.3f\n",md,it,f); bool ok=true; for(int i=0;i<n;i++) if(act[i]&&h[i]>0) ok=false; if(f>best) best=f; if(ok) break; } }
  return best; }
inline double mid(double a,double b){ double ka=max(a/(1-a),1e-4),kb=b>=1-1e-7?1e7:b/(1-b); if(b>=1&&ka>1e6) return .5*(a+b); if(kb<=1e-4) return .5*(a+b); if(kb/ka>2.5){ double k=sqrt(ka*kb); return k/(1+k); } return .5*(a+b); }
inline double wid(double a,double b){ double ka=min(max(a/(1-a+1e-300),1e-3),1e7),kb=b>=1-1e-7?1e7:max(b/(1-b),1e-3); return max(b-a,min(1.,log(kb/ka)/4)); }
struct Nd{ double lo[8],hi[8],lb[8],cv[8]; int m; };
double tot(const Nd&x){ double s=0; for(int j=0;j<x.m;j++) s+=x.lb[j]; return s; }
void upd(Nd&x,int from){ for(int j=from;j<x.m;j++){ double c; double b=stage(j,x.lo,x.hi,&c); x.lb[j]=max(x.lb[j],b); x.cv[j]=c; } }
mutex mu; condition_variable cv_; vector<Nd> st; int busy=0; atomic<long> cnt(0),pr(0); bool stop_=false; double maxs; chrono::steady_clock::time_point t0; long byd[9]={0};
void work(){ vector<Nd> loc; while(true){ Nd x; if(loc.empty()){ unique_lock<mutex> lk(mu); while(st.empty()&&busy>0&&!stop_) cv_.wait(lk); if(stop_||st.empty()){ cv_.notify_all(); return; } x=st.back(); st.pop_back(); busy++; } else { x=loc.back(); loc.pop_back(); }
    long c=++cnt; if((c&1023)==0&&chrono::duration<double>(chrono::steady_clock::now()-t0).count()>maxs){ stop_=true; } if(stop_){ lock_guard<mutex> lk(mu); st.push_back(x); for(auto&y:loc) st.push_back(y); busy--; cv_.notify_all(); return; }
    double cs=0; for(int j=0;j<x.m;j++) cs+=x.cv[j]; if(tot(x)<T){ if(x.m<J&&cs<T+.02*T){ Nd y=x; int d=x.m; y.m++; y.lo[d]=0;y.hi[d]=1;y.lb[d]=0; upd(y,d); if(tot(y)<T) loc.push_back(y); else pr++; }
      else { double bs=-1; Nd b1,b2; int js=0; double dm=-1; for(int j=0;j<x.m;j++){ double q=min(x.cv[j],T)-x.lb[j]; if(q>dm){ dm=q; js=j; } }
        int bd=-1; double bm=0,la=0,lb_=0; for(int d=0;d<=js;d++){ double w=x.hi[d]-x.lo[d]; if(w<1e-10) continue; double m=mid(x.lo[d],x.hi[d]),q,h0=x.hi[d],l0=x.lo[d]; x.hi[d]=m; double A=max(x.lb[js],stage(js,x.lo,x.hi,&q)); x.hi[d]=h0; x.lo[d]=m; double Bq=max(x.lb[js],stage(js,x.lo,x.hi,&q)); x.lo[d]=l0; double s=(min(A,T)-x.lb[js])+(min(Bq,T)-x.lb[js])+.05*dm*wid(x.lo[d],x.hi[d]); if(s>bs){ bs=s; bd=d; bm=m; la=A; lb_=Bq; } }
        if(bs>=0){ b1=x; b2=x; b1.hi[bd]=bm; b2.lo[bd]=bm; b1.lb[js]=la; b2.lb[js]=lb_; upd(b1,bd); if(true) upd(b2,bd); } if(bs<0){ lock_guard<mutex> lk(mu); printf("box too small:"); for(int j=0;j<x.m;j++) printf(" [%.12f +%.1e] k=%.6g lb %.2f cv %.2f",x.lo[j],x.hi[j]-x.lo[j],x.lo[j]/(1-x.lo[j]),x.lb[j],x.cv[j]); puts(""); fflush(stdout); exit(1); } for(Nd*q:{&b1,&b2}) if(tot(*q)<T) loc.push_back(*q); else pr++; } } else pr++;
    if(loc.size()>6){ lock_guard<mutex> lk(mu); if(st.size()<64){ st.push_back(loc.front()); loc.erase(loc.begin()); cv_.notify_one(); } } if(loc.empty()){ lock_guard<mutex> lk(mu); busy--; cv_.notify_all(); } } }
int main(int ac,char**av){ N=atoi(av[1]);J=atoi(av[2]);T=atof(av[3]); maxs=atof(av[5]); int th=atoi(av[6]); z0=10./N; FILE*f=fopen(av[4],"r"); for(int t=0;t<NT;t++) for(int j=0;j<8;j++) if(fscanf(f,"%lf",&dat[t][j])!=1) return 1; for(int t=0;t<NT;t++){ double p=t*N/20.; ea[t]=(int)floor(p+1e-9); eh[t]=fabs(p-ea[t])>.25; } tables();
  if(ac>7&&av[7][0]=='c'){ int nb=atoi(av[8]); srand48(atoi(av[9])); long bad=0,use=0,pts=0,sharp=0; double worst=1e9,tight=0; for(int b=0;b<nb;b++){ int j=lrand48()%J; double lo[8],hi[8],wd=pow(10.,-4+4*drand48()); for(int l=0;l<=j;l++){ double x=-6+drand48()*20,w=wd*(.3+drand48()); if(l&&drand48()<.3) x=log(lo[l-1]/(1-lo[l-1])+1e-12); double ka=exp(x-w),kb=exp(x+w); lo[l]=drand48()<.04?0:ka/(1+ka); hi[l]=drand48()<.04?1:kb/(1+kb); }
      double c,bd=stage(j,lo,hi,&c); if(bd<=0) continue; use++; double mn=1e99; for(int r=0;r<120;r++){ double p[8],q; for(int l=0;l<=j;l++){ double z=drand48(); if(drand48()<.4) z=z<.5?0:1; p[l]=lo[l]+z*(hi[l]-lo[l]); } double qu; stage(j,p,p,&q,&qu); if(qu<=q*1.0001+1e-6) sharp++; mn=min(mn,qu); pts++; } if(mn<bd*(1-1e-9)-1e-9) bad++; worst=min(worst,mn-bd); tight=max(tight,bd/mn); } printf("N %d boxes with a positive bound %ld points %ld (sharp %ld) violations %ld smallest margin %.3g closest ratio %.9f\n",N,use,pts,sharp,bad,worst,tight); return 0; }
  if(ac>7&&av[7][0]=='b'){ dbg=true; double lo[8],hi[8]; for(int j=0;j<J;j++){ lo[j]=atof(av[8+2*j]); hi[j]=atof(av[9+2*j]); } double c; double b=stage(J-1,lo,hi,&c); printf("stage %d centre %.3f bound %.3f\n",J,c,b); return 0; }
  if(ac>7){ double u[8]; double s=0; for(int j=0;j<J;j++){ double k=atof(av[7+j]); u[j]=k/(1+k); } double w=ac>7+J?atof(av[7+J]):0; double lo[8],hi[8]; for(int j=0;j<J;j++){ lo[j]=max(0.,u[j]-w); hi[j]=min(1.,u[j]+w); } for(int j=0;j<J;j++){ double c,b=stage(j,lo,hi,&c); printf("stage %d centre %.4f box bound %.4f\n",j+1,c,b); s+=b; } printf("sum of box bounds %.4f\n",s); return 0; }
  t0=chrono::steady_clock::now(); Nd r; r.m=1; r.lo[0]=0;r.hi[0]=1; for(int j=0;j<8;j++) r.lb[j]=r.cv[j]=0; upd(r,0); st.push_back(r); vector<thread> tt; for(int i=0;i<th;i++) tt.emplace_back(work); for(auto&x:tt) x.join(); double s=chrono::duration<double>(chrono::steady_clock::now()-t0).count();
  for(size_t i=0;i<st.size();i+=max<size_t>(1,st.size()/12)){ auto&x=st[i]; printf("  left:"); for(int j=0;j<x.m;j++) printf(" [%.6f,%.6f]",x.lo[j],x.hi[j]); printf(" lb"); for(int j=0;j<x.m;j++) printf(" %.1f(%.1f)",x.lb[j],x.cv[j]); puts(""); }
  printf("RESULT N %d stages %d T %.4f %s boxes %ld pruned %ld left %zu %.1fs\n",N,J,T,(!stop_&&st.empty())?"PROVED":"OPEN",cnt.load(),pr.load(),st.size(),s); }
