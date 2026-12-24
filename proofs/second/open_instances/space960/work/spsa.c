#include <stdlib.h>
#include <math.h>
#include <string.h>
static unsigned long long S; static inline double U(){ S^=S<<13;S^=S>>7;S^=S<<17; return (S>>11)*(1.0/9007199254740992.0);}
static inline float pen(const float*w,const float*lo,const float*hi,int N){ float p=0; for(int i=0;i<N;i++){ float a=w[i]-hi[i],b=lo[i]-w[i]; a=a>0?a:0; b=b>0?b:0; p+=a+b+(a*a+b*b)*.1f; } return p; }
// Z: n x N, row e = response of all outputs (n stresses, then displacements) to q_e
long run(int n,int N,int*a,float*Z,float*w,const float*lo,const float*hi,long its,double T,double lam,unsigned long long seed,double*Eio,int maxacc){
  S=seed*0x9E3779B97F4A7C15ULL+1; float*wn=malloc(N*4),*ze=malloc(N*4); double P=pen(w,lo,hi,N); int sum=0; for(int i=0;i<n;i++) sum+=a[i]; long acc=0,it;
  for(it=0;it<its&&acc<maxacc;it++){ int e=(int)(U()*n); int d; double r=U(); if(a[e]==1) { d=r<.85?1:2; if(U()<.6) continue; } else if(a[e]==10) d=-1; else d=r<.5?-1:(r<.55&&a[e]>2?-2:1); if(a[e]+d>10||a[e]+d<1) continue;
    const float*z=Z+(long)e*N; float den=1+d*z[e]; if(den<1e-6f) continue; float c=d*w[e]/den; for(int i=0;i<N;i++) wn[i]=w[i]-c*z[i]; double Pn=pen(wn,lo,hi,N); double dE=d+lam*(Pn-P); if(dE<=0||U()<exp(-dE/T)){ a[e]+=d; sum+=d; P=Pn; memcpy(w,wn,N*4); float g=d/den; memcpy(ze,z,N*4);
      for(int j=0;j<n;j++){ float h=g*ze[j]; float*zj=Z+(long)j*N; for(int i=0;i<N;i++) zj[i]-=h*ze[i]; } acc++; } }
  Eio[0]=sum; Eio[1]=P; Eio[2]=(double)it; free(wn); free(ze); return acc; }
