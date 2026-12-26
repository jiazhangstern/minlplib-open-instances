#pragma once
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <immintrin.h>
using namespace std;
extern double W,F[105]; extern double Bt[384][112]; alignas(64) inline double Bi[105][384]; double certify(const double*,const signed char*,const signed char[3][384]);
const int R=105,M=108,MP=112,K=384,NS=3*K,oR=NS,oU=NS+R,oV=NS+2*R,oT=NS+3*R,NC=NS+3*R+3; const double CN[3]={61,8,7},WQ[3]={.75,.125,.125}; const double INF=1e30;
struct alignas(64) LP{
 double bi[M][MP]; double xB[MP],d[NC+8],lo[NC+8],up[NC+8],be[MP]; int bas[M]; int pos[NC]; /* pos: row if basic, -1 at lower, -2 at upper */ long piv=0,refa=0; int since=0; double obj; signed char sg[R]; signed char st[3][K];
 static inline double PC[NS]; static void perturb(double e,unsigned z){ for(int j=0;j<NS;j++){ z=z*1664525u+1013904223u; PC[j]=e*(.5+.5*(z>>8)/16777216.); } }   // tiny costs against stalling; certificates do not use them
 static double cost(int j){ return j<NS?PC[j]:j>=oU&&j<oT?W:0.; }
 alignas(64) double dir[NC+8],rg[NC+8]; // dir: 1 at lower, -1 at upper, 0 basic or fixed; rg: range
 void sd(int j){ rg[j]=min(up[j]-lo[j],1e30); dir[j]=pos[j]>=0||lo[j]==up[j]?0:pos[j]==-1?1:-1; }
 double val(int j)const{ return pos[j]==-2?up[j]:lo[j]; }
 void col(int j,double*a)const{ memset(a,0,sizeof(double)*MP); if(j<NS){ int q=j/K,p=j%K; double w=WQ[q]; for(int i=0;i<R;i++) a[i]=w*Bt[p][i]; a[R+q]=1; } else if(j<oU) a[j-oR]=-1; else if(j<oV) a[j-oU]=1; else if(j<oT) a[j-oV]=-1; else a[R+j-oT]=1; }
 void mv(const double*a,double*o)const{ for(int i=0;i<M;i++){ const double*b=bi[i]; double s=0; for(int k=0;k<MP;k++) s+=b[k]*a[k]; o[i]=s; } }
 void init(){ for(int j=0;j<NC;j++){ lo[j]=0; up[j]=j<NS?1:INF; pos[j]=-1; d[j]=cost(j); } for(int i=0;i<R;i++){ lo[oR+i]=-F[i]; up[oR+i]=F[i]; sg[i]=0; } for(int q=0;q<3;q++){ up[oT+q]=CN[q]; } memset(st,0,sizeof st); memset(bi,0,sizeof bi); for(int i=0;i<R;i++){ bas[i]=oR+i; pos[oR+i]=i; bi[i][i]=-1; } for(int q=0;q<3;q++){ bas[R+q]=oT+q; pos[oT+q]=R+q; bi[R+q][R+q]=1; } for(int i=0;i<M;i++) be[i]=1; recompute(); }
 void rhs(double*b)const{ double r[MP]={0}; r[R]=CN[0]; r[R+1]=CN[1]; r[R+2]=CN[2]; for(int j=0;j<NC;j++) if(pos[j]<0){ double v=val(j); if(v==0) continue; if(j<NS){ int q=j/K,p=j%K; double w=WQ[q]*v; for(int i=0;i<R;i++) r[i]-=w*Bt[p][i]; r[R+q]-=v; } else if(j<oU) r[j-oR]+=v; else if(j<oV) r[j-oU]-=v; else if(j<oT) r[j-oV]+=v; else r[R+j-oT]-=v; } memcpy(b,r,sizeof r); }
 void duals(double*y)const{ memset(y,0,sizeof(double)*MP); for(int i=0;i<M;i++){ double c=cost(bas[i]); if(c!=0) for(int k=0;k<MP;k++) y[k]+=c*bi[i][k]; } }
 void row(const double*r,double*al)const{ // al_j = r^T A_j for all columns
  alignas(64) double g[K]; for(int b=0;b<K;b+=64){ __m512d a[8]; for(int z=0;z<8;z++) a[z]=_mm512_setzero_pd(); for(int i=0;i<R;i++){ if(r[i]==0) continue; __m512d v=_mm512_set1_pd(r[i]); const double*q=Bi[i]+b; for(int z=0;z<8;z++) a[z]=_mm512_fmadd_pd(v,_mm512_load_pd(q+8*z),a[z]); } for(int z=0;z<8;z++) _mm512_store_pd(g+b+8*z,a[z]); }
  for(int q=0;q<3;q++){ double w=WQ[q],c=r[R+q]; double*o=al+q*K; for(int p=0;p<K;p++) o[p]=w*g[p]+c; } for(int i=0;i<R;i++){ al[oR+i]=-r[i]; al[oU+i]=r[i]; al[oV+i]=-r[i]; } for(int q=0;q<3;q++) al[oT+q]=r[R+q]; }
 void recompute(){ alignas(64) double b[MP],y[MP],al[NC+8]; rhs(b); mv(b,xB); duals(y); row(y,al); for(int j=0;j<NC;j++) d[j]=pos[j]>=0?0:cost(j)-al[j]; objective(); 
   // repair dual infeasibility by moving boxed variables to the other bound
   bool fl=false; for(int j=0;j<NC;j++) if(pos[j]<0&&up[j]<INF&&up[j]>lo[j]){ if(pos[j]==-1&&d[j]<-1e-12){ pos[j]=-2; fl=true; } else if(pos[j]==-2&&d[j]>1e-12){ pos[j]=-1; fl=true; } } if(fl){ rhs(b); mv(b,xB); objective(); } for(int j=0;j<NC;j++) sd(j); for(int j=NC;j<NC+8;j++) dir[j]=rg[j]=0; }
 void objective(){ double o=0; for(int i=0;i<M;i++) if(bas[i]>=oU&&bas[i]<oT) o+=W*xB[i]; obj=o; }   // misfit part only
 bool refactor(){ refa++; since=0; static thread_local double a[M][2*M]; for(int i=0;i<M;i++) for(int k=0;k<2*M;k++) a[i][k]=k==M+i; double c[MP]; for(int k=0;k<M;k++){ col(bas[k],c); for(int i=0;i<M;i++) a[i][k]=c[i]; }
   for(int k=0;k<M;k++){ int pi=k; for(int i=k+1;i<M;i++) if(fabs(a[i][k])>fabs(a[pi][k])) pi=i; if(fabs(a[pi][k])<1e-11) return false; if(pi!=k) for(int z=k;z<2*M;z++) swap(a[k][z],a[pi][z]); double v=1/a[k][k]; for(int z=k;z<2*M;z++) a[k][z]*=v; for(int i=0;i<M;i++) if(i!=k){ double f=a[i][k]; if(f!=0) for(int z=k;z<2*M;z++) a[i][z]-=f*a[k][z]; } }
   for(int i=0;i<M;i++){ memset(bi[i],0,sizeof bi[i]); for(int k=0;k<M;k++) bi[i][k]=a[i][M+k]; } recompute(); return true; }
 // change of bounds of column j
 void bounds(int j,double l,double u){ double v0=pos[j]<0?val(j):0; lo[j]=l; up[j]=u; if(pos[j]<0){ if(pos[j]==-2&&u>=INF) pos[j]=-1; if(l==u) pos[j]=-1; else if(d[j]>=0||u>=INF) pos[j]=-1; else pos[j]=-2; double dv=val(j)-v0; if(dv!=0){ alignas(64) double a[MP],o[MP]; col(j,a); mv(a,o); for(int i=0;i<M;i++) xB[i]-=dv*o[i]; } } sd(j); }
 void sign(int i,int s){ sg[i]=s; if(s==0) bounds(oR+i,-F[i],F[i]); else bounds(oR+i,s*F[i],s*F[i]); }
 void fixv(int j,int s){ st[j/K][j%K]=s; bounds(j,s>0?1:0,s<0?0:1); }
 // dual simplex; returns 0 optimal (obj), 1 certified >= tau, 2 trouble (no information)
 int solve(double tau,int maxit){ alignas(64) double al[NC+8],aq[MP],a[MP],ta[MP],fl[MP]; int tried=0; double thr=tau+1e-9; const double ft=1e-9; 
  for(int it=0;;it++){
   if(since>=300) if(!refactor()) return 2;
   if(obj>=thr){ double y[MP]; duals(y); if(certify(y,sg,st)>=tau) return 1; thr=obj+1e-6; }
   if(it>=maxit) return 2;
   int r=-1; double bs=0; for(int i=0;i<M;i++){ int j=bas[i]; double v=xB[i]<lo[j]?lo[j]-xB[i]:xB[i]>up[j]?xB[i]-up[j]:0; if(v>ft){ double s=v*v/be[i]; if(s>bs) bs=s,r=i; } }
   if(r<0){ if(since>50&&obj>=tau-1e-5){ if(!refactor()) return 2; if(tried++<3) continue; } if(obj>=tau-1e-5){ double y[MP]; duals(y); if(certify(y,sg,st)>=tau) return 1; } return 0; }
   int jl=bas[r]; bool low=xB[r]<lo[jl]; double inf=low?lo[jl]-xB[r]:xB[r]-up[jl]; const double*rr=bi[r]; row(rr,al);
   // candidates
   alignas(64) static thread_local double ra[NC+8]; static thread_local pair<double,int> hp[NC]; const __m512d sg8=_mm512_set1_pd(low?-1.:1.),big=_mm512_set1_pd(1e300),eps=_mm512_set1_pd(1e-9); __m512d mcap=big,mmin=big;
   for(int j=0;j<NC;j+=8){ __m512d z=_mm512_mul_pd(_mm512_mul_pd(sg8,_mm512_load_pd(al+j)),_mm512_load_pd(dir+j)); __mmask8 k=_mm512_cmp_pd_mask(z,eps,_CMP_GT_OQ); __m512d q=big; if(k) q=_mm512_mask_div_pd(big,k,_mm512_abs_pd(_mm512_load_pd(d+j)),z); _mm512_store_pd(ra+j,q); mmin=_mm512_min_pd(mmin,q); if(k&&j+8>oR){ __mmask8 f=_mm512_cmp_pd_mask(_mm512_load_pd(rg+j),_mm512_set1_pd(1e20),_CMP_GT_OQ); mcap=_mm512_mask_min_pd(mcap,f,mcap,q); } }
   double cap=_mm512_reduce_min_pd(mcap),mn=_mm512_reduce_min_pd(mmin); int n=0;
   if(mn<1e299){ double T=max(4*mn,1e-9); const __m512d aa=_mm512_set1_pd(0); while(true){ if(T>=cap) T=cap; __m512d t8=_mm512_set1_pd(T),su=aa; for(int j=0;j<NC;j+=8){ __mmask8 k=_mm512_cmp_pd_mask(_mm512_load_pd(ra+j),t8,_CMP_LE_OQ); if(k) su=_mm512_mask3_fmadd_pd(_mm512_abs_pd(_mm512_load_pd(al+j)),_mm512_load_pd(rg+j),su,k); } if(T>=cap||T>1e299||_mm512_reduce_add_pd(su)>inf) break; T*=4; }
    T=min(T*(1+1e-9)+1e-13,1e299); __m512d t8=_mm512_set1_pd(T); for(int j=0;j<NC;j+=8){ unsigned k=_mm512_cmp_pd_mask(_mm512_load_pd(ra+j),t8,_CMP_LE_OQ); while(k){ int b=__builtin_ctz(k); k&=k-1; hp[n++]={-ra[j+b],j+b}; } } make_heap(hp,hp+n); }
   if(n==0){ if(since>0&&tried<3){ tried++; if(!refactor()) return 2; continue; } return 2; }
   // long step: pass boxed candidates while the slope stays positive
   double slope=inf; int q=-1; int nf=0; static thread_local int fj[NC]; int left=n;
   while(true){ // smallest ratio among the rest, near ties: largest pivot
    pop_heap(hp,hp+left); int j=hp[left-1].second; double p=fabs(al[j]); 
    if(p<1e-5&&left>1){ pair<double,int> a0=hp[left-1]; int bt=0; for(int e=0;e<4&&left-2-e>=0;e++){ pop_heap(hp,hp+left-1-e); bt=e+1; if(-hp[left-2-e].first>-a0.first+1e-10) break; if(fabs(al[hp[left-2-e].second])>p){ swap(hp[left-1],hp[left-2-e]); j=hp[left-1].second; p=fabs(al[j]); break; } } for(int e=bt-1;e>=0;e--) push_heap(hp,hp+left-1-e); }
    double dec=up[j]>=INF?1e300:p*(up[j]-lo[j]); if(slope-dec<0||left==1){ q=j; break; } slope-=dec; fj[nf++]=j; left--; }
   if(fabs(al[q])<1e-7&&since>0){ if(!refactor()) return 2; if(++tried>5) return 2; continue; }
   if(nf){ memset(fl,0,sizeof fl); for(int k=0;k<nf;k++){ int j=fj[k]; double dv=pos[j]==-1?up[j]-lo[j]:lo[j]-up[j]; pos[j]=pos[j]==-1?-2:-1; dir[j]=-dir[j]; if(j<NS){ int z=j/K,p=j%K; double w=WQ[z]*dv; for(int i=0;i<R;i++) fl[i]+=w*Bt[p][i]; fl[R+z]+=dv; } else { col(j,a); for(int i=0;i<M;i++) fl[i]+=dv*a[i]; } } mv(fl,a); for(int i=0;i<M;i++) xB[i]-=a[i]; }
   col(q,a); mv(a,aq); double p=aq[r]; if(fabs(p-al[q])>1e-6*(1+fabs(p))&&since>0){ if(!refactor()) return 2; if(++tried>5) return 2; continue; }
   double target=low?lo[jl]:up[jl]; double tp=(xB[r]-target)/p; double td=d[q]/al[q]; double vq=val(q)+tp; 
   mv(rr,ta); // for the weights
   for(int i=0;i<M;i++) xB[i]-=tp*aq[i]; for(int j=0;j<NC;j++) d[j]-=td*al[j]; d[jl]=-td; d[q]=0;
   double ber=0; for(int k=0;k<M;k++) ber+=rr[k]*rr[k]; for(int i=0;i<M;i++) if(i!=r){ double f=aq[i]/p; be[i]=max(be[i]-2*f*ta[i]+f*f*ber,1e-4); } be[r]=max(ber/(p*p),1e-4);
   double ip=1/p; for(int k=0;k<MP;k++) bi[r][k]*=ip; for(int i=0;i<M;i++) if(i!=r){ double f=aq[i]; if(f!=0) for(int k=0;k<MP;k++) bi[i][k]-=f*bi[r][k]; }
   pos[jl]=low?-1:-2; if(lo[jl]==up[jl]) pos[jl]=-1; pos[q]=r; bas[r]=q; sd(jl); sd(q); xB[r]=vq; since++; piv++;
   for(int i=0;i<M;i++) if(pos[bas[i]]!=i) abort();
   objective(); } }
 void primal(double*x,double*rho)const{ // x_i (row value r_i or activity), rho
  for(int p=0;p<K;p++) rho[p]=0; for(int j=0;j<NS;j++){ double v=pos[j]>=0?xB[pos[j]]:val(j); rho[j%K]+=WQ[j/K]*v; } for(int i=0;i<R;i++) x[i]=0; for(int p=0;p<K;p++) if(rho[p]!=0) for(int i=0;i<R;i++) x[i]+=rho[p]*Bt[p][i]; }
};
