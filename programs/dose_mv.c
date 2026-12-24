/* dosemin2d: widths (a,b,c) fixed, 6-D branch and bound over the three shot positions. Bound for a box: LP duals at the centre, then the Lagrangian separates into three 2-D maximisations bounded by Taylor expansion.
   usage: dose_bb a b c target seconds [sum] */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include "dose_tab.h"
#define ST 1024.0
#define mn(x,y) ((x)<(y)?(x):(y))
#define mx(x,y) ((x)>(y)?(x):(y))
static double T[4][4][NT+2],M3[4][NT/64+2],TM=1.8; /* D, D', D'', third-derivative bound by bins of 1/16 */
static void init(){const double s=1/sqrt(2*M_PI); /* GAMS errorf is the standard normal distribution function */for(int w=0;w<4;w++){for(int i=0;i<=NT+1;i++){double r=i/ST;const double*a=CF[w];double u=a[2]+a[3]*r,v=a[5]+a[6]*r,g=s*exp(-u*u/2),h=s*exp(-v*v/2);T[w][0][i]=a[0]+a[1]*.5*erfc(-u/M_SQRT2)-a[4]*.5*erfc(-v/M_SQRT2);T[w][1][i]=a[1]*a[3]*g-a[4]*a[6]*h;T[w][2][i]=a[1]*a[3]*a[3]*g*(-u)-a[4]*a[6]*a[6]*h*(-v);T[w][3][i]=a[1]*a[3]*a[3]*a[3]*g*(u*u-1)-a[4]*a[6]*a[6]*a[6]*h*(v*v-1);}
  for(int b=0;b<=NT/64;b++){double m=0;for(int i=b*64;i<=mn(NT,b*64+64);i++){double r=mx(i/ST,1e-3);/* bound on any third directional derivative of a radial function: |D'''|+3(|D''|/r+|D'|/r^2) */double z=fabs(T[w][3][i])+3*(fabs(T[w][2][i])/r+fabs(T[w][1][i])/(r*r));m=mx(m,z);}M3[w][b]=m*1.02;}}}
static inline double tb(int w,int o,double r){double x=r*ST;int i=(int)x;if(i>=NT)i=NT-1;double f=x-i;return T[w][o][i]*(1-f)+T[w][o][i+1]*f;}
typedef struct{float lo[3][2],hi[3][2];}Bx;
static int W3[3];
/* dual active-set LP: min c t, rows A t>=1 (p), A t<=2 (p), 0<=t<=TM. returns 1 optimal (lam,mu,val,t), 0 infeasible with ray in lam,mu */
static double lm2[2*NP],vio;
static int lp(const double A[3][NP],const double Z[3][NP],const double*c,double*lm,double*t,double*val){int act[3]={-1,-2,-3};double y[3]={c[0],c[1],c[2]};double N[3][3]={{1,0,0},{0,1,0},{0,0,1}},b[3]={0,0,0};
 for(int it=0;it<200;it++){double I[3][3],d=N[0][0]*(N[1][1]*N[2][2]-N[1][2]*N[2][1])-N[0][1]*(N[1][0]*N[2][2]-N[1][2]*N[2][0])+N[0][2]*(N[1][0]*N[2][1]-N[1][1]*N[2][0]);if(fabs(d)<1e-13)return -1;
  for(int i=0;i<3;i++)for(int j=0;j<3;j++){int a=(j+1)%3,e=(j+2)%3,p=(i+1)%3,q=(i+2)%3;I[i][j]=(N[a][p]*N[e][q]-N[a][q]*N[e][p])/d;}
  for(int i=0;i<3;i++)t[i]=I[i][0]*b[0]+I[i][1]*b[1]+I[i][2]*b[2];
  double wv=1e-9;int wi=-100;for(int p=0;p<NP;p++){double s=A[0][p]*t[0]+A[1][p]*t[1]+A[2][p]*t[2];if(1-s>wv){wv=1-s;wi=p;}s=Z[0][p]*t[0]+Z[1][p]*t[1]+Z[2][p]*t[2];if(s-2>wv){wv=s-2;wi=NP+p;}}for(int k=0;k<3;k++){if(-t[k]>wv){wv=-t[k];wi=-1-k;}if(t[k]-TM>wv){wv=t[k]-TM;wi=-11-k;}}
  if(wi==-100){memset(lm,0,2*NP*sizeof(double));*val=0;for(int j=0;j<3;j++){if(act[j]>=0)lm[act[j]]+=mx(0,y[j]);*val+=y[j]*b[j];}return 1;}
  double n[3],bb;if(wi>=NP){for(int k=0;k<3;k++)n[k]=-Z[k][wi-NP];bb=-2;}else if(wi>=0){for(int k=0;k<3;k++)n[k]=A[k][wi];bb=1;}else if(wi>-10){n[0]=n[1]=n[2]=0;n[-1-wi]=1;bb=0;}else{n[0]=n[1]=n[2]=0;n[-11-wi]=-1;bb=-TM;}
  double al[3];for(int j=0;j<3;j++)al[j]=n[0]*I[0][j]+n[1]*I[1][j]+n[2]*I[2][j];
  int q=-1;double th=1e300;for(int j=0;j<3;j++)if(al[j]>1e-11){double r=y[j]/al[j];if(r<th){th=r;q=j;}}
  if(q<0){memset(lm2,0,2*NP*sizeof(double));*val=0;for(int j=0;j<3;j++){if(act[j]>=0)lm2[act[j]]+=mx(0,y[j]);*val+=y[j]*b[j];}vio=wv;memset(lm,0,2*NP*sizeof(double));if(wi>=0)lm[wi]+=1;for(int j=0;j<3;j++)if(act[j]>=0)lm[act[j]]+=mx(0,-al[j]);return 0;}
  for(int j=0;j<3;j++)y[j]-=th*al[j];y[q]=th;act[q]=wi;for(int k=0;k<3;k++)N[q][k]=n[k];b[q]=bb;}
 return -1;}
/* larger LP with first-order movement of the shots: (t_k, t_k*shift) = sum over the 4 corners of the box, 12 nonnegative weights. Only used to choose multipliers; the bound is re-evaluated from them. */
#define NN 12
static double lpA[NN][NP],lpC[NN];
static int lpn(double*lm){int act[NN];double y[NN],b[NN],Iv[NN][NN],w[NN];for(int i=0;i<NN;i++){act[i]=-1-i;y[i]=lpC[i];b[i]=0;for(int j=0;j<NN;j++)Iv[i][j]=i==j;if(lpC[i]<=0)return -1;}
 for(int it=0;it<400;it++){for(int i=0;i<NN;i++){w[i]=0;for(int j=0;j<NN;j++)w[i]+=Iv[i][j]*b[j];}
  static double S[NP];memset(S,0,sizeof S);for(int i=0;i<NN;i++)if(w[i]!=0)for(int p=0;p<NP;p++)S[p]+=lpA[i][p]*w[i];
  double wv=1e-8;int wi=-100;for(int p=0;p<NP;p++){if(1-S[p]>wv){wv=1-S[p];wi=p;}if(S[p]-2>wv){wv=S[p]-2;wi=NP+p;}}for(int i=0;i<NN;i++)if(-w[i]>wv){wv=-w[i];wi=-1-i;}
  for(int k=0;k<3;k++){double z=w[4*k]+w[4*k+1]+w[4*k+2]+w[4*k+3]-TM;if(z>wv){wv=z;wi=-21-k;}}
  if(wi==-100){memset(lm,0,2*NP*sizeof(double));for(int j=0;j<NN;j++)if(act[j]>=0)lm[act[j]]+=mx(0,y[j]);return 1;}
  double n[NN],bb;for(int i=0;i<NN;i++)n[i]=0;if(wi>=NP){for(int i=0;i<NN;i++)n[i]=-lpA[i][wi-NP];bb=-2;}else if(wi>=0){for(int i=0;i<NN;i++)n[i]=lpA[i][wi];bb=1;}else if(wi>-20){n[-1-wi]=1;bb=0;}else{int k=-21-wi;for(int j=0;j<4;j++)n[4*k+j]=-1;bb=-TM;}
  double al[NN];for(int j=0;j<NN;j++){al[j]=0;for(int i=0;i<NN;i++)al[j]+=n[i]*Iv[i][j];}
  int q=-1;double th=1e300,ab=0;for(int j=0;j<NN;j++)if(al[j]>1e-9){double r=mx(0,y[j])/al[j];if(r<th-1e-12||(r<=th+1e-12&&al[j]>ab)){th=r;q=j;ab=al[j];}}
  if(q<0)return 0;for(int j=0;j<NN;j++)y[j]-=th*al[j];y[q]=th;act[q]=wi;b[q]=bb;
  for(int i=0;i<NN;i++){double z=Iv[i][q]/al[q];for(int j=0;j<NN;j++)if(j!=q)Iv[i][j]-=z*al[j];Iv[i][q]=z;}}
 return -1;}
int main(int c,char**v){init();for(int k=0;k<3;k++)W3[k]=atoi(v[1+k]);double tg=atof(v[4]),TL=atof(v[5]);long nl=0,nk=0;double HM=getenv("HM")?atof(getenv("HM")):.15;long cap=6000000,ns=0,nn=0,ninf=0,nb=0,nsym=0,sm=0;Bx*st=malloc(cap*sizeof(Bx));Bx r;for(int k=0;k<3;k++){r.lo[k][0]=5;r.hi[k][0]=18;r.lo[k][1]=6;r.hi[k][1]=15;}if(getenv("SPL")){long q=atol(getenv("SPL"));static const int KK[40]={2,2,0,1,2,2,0,1,0,1,2,2,0,1,0,1,2,2,0,1,0,1,2,2,0,1,0,1,2,2,0,1,0,1,2,2,0,1,0,1},AA[40]={0,1,1,1,0,1,0,0,1,1,0,1,0,0,1,1,0,1,0,0,1,1,0,1,0,0,1,1,0,1,0,0,1,1,0,1,0,0,1,1};int nb_=atoi(getenv("NB"));for(int i=0;i<nb_;i++,q/=2){int k=KK[i],a=AA[i];float m=.5f*(r.lo[k][a]+r.hi[k][a]);if(q&1)r.lo[k][a]=m;else r.hi[k][a]=m;}}st[ns++]=r;double best=1e9,bp[6]={0},bt[3]={0},V=0;time_t t0=time(0);static double A[3][NP],R[3][NP],lm[2*NP];
 int chk=c>6;double px[6];if(chk)for(int i=0;i<6;i++)px[i]=atof(v[6+i]); /* follow only boxes that hold the given point; report the smallest bound margin */
 while(ns){Bx x=st[--ns];nn++;if((nn&1023)==0&&time(0)-t0>TL){ns++;break;}
  double vol=1;for(int k=0;k<3;k++)vol*=(double)(x.hi[k][0]-x.lo[k][0])*(x.hi[k][1]-x.lo[k][1])/117.;
  if(!chk&&((W3[0]==W3[1]&&x.lo[0][0]>x.hi[1][0])||(W3[1]==W3[2]&&x.lo[1][0]>x.hi[2][0]))){nsym++;V+=vol;continue;}
  double cx[3][2],h[3][2],cc[3];for(int k=0;k<3;k++){for(int i=0;i<2;i++){cx[k][i]=.5*((double)x.lo[k][i]+x.hi[k][i]);h[k][i]=.5*((double)x.hi[k][i]-x.lo[k][i]);}double S=0;int w=W3[k];for(int p=0;p<NP;p++){double a=cx[k][0]-PX[p],b=cx[k][1]-PY[p];R[k][p]=sqrt(a*a+b*b);A[k][p]=tb(w,0,R[k][p]);S+=A[k][p];}cc[k]=TOT[w]-S;}
  /* interval LP: doses at their best/worst over the box; valid relaxation, moderate duals */
  static double U[3][NP],Lo[3][NP];double cu[3];for(int k=0;k<3;k++){int w=W3[k];double S=0;for(int p=0;p<NP;p++){double a=fabs(cx[k][0]-PX[p]),b=fabs(cx[k][1]-PY[p]),u=mx(0,a-h[k][0]),z=mx(0,b-h[k][1]);U[k][p]=tb(w,0,sqrt(u*u+z*z))+1e-6;u=a+h[k][0];z=b+h[k][1];Lo[k][p]=tb(w,0,sqrt(u*u+z*z))-1e-6;S+=U[k][p];}cu[k]=TOT[w]-S;}
  double t[3],val=0;int s=-1,s0=-1,dead=0;double E[3];for(int k=0;k<3;k++)E[k]=mx(h[k][0],h[k][1])*(W3[k]+1);
  if(cu[0]>0&&cu[1]>0&&cu[2]>0){s0=lp((const double(*)[NP])U,(const double(*)[NP])Lo,cu,lm,t,&val);
   /* re-evaluate the bound from the multipliers themselves */
   if(s0>=0){double L=0,sc=0;for(int p=0;p<NP;p++){L+=lm[p]-2*lm[NP+p];sc+=lm[p]+lm[NP+p];}for(int k=0;k<3;k++){double rc=s0?cu[k]:0;for(int p=0;p<NP;p++)rc-=lm[p]*U[k][p]-lm[NP+p]*Lo[k][p];if(rc<0)L+=TM*rc;}
    if(s0==0&&L>1e-9*(1+sc)){dead=1;ninf++;}if(s0==1&&L>=tg){dead=1;nb++;}
    if(chk&&dead){printf("point excluded by interval LP: status %d L %.6f\n",s0,L);return 0;}}}
  s=s0;
  if(!dead&&s0==1&&(nn&15)==0){double v2;static double l2[2*NP];double t2[3];if(cc[0]>0&&cc[1]>0&&cc[2]>0&&lp((const double(*)[NP])A,(const double(*)[NP])A,cc,l2,t2,&v2)==1&&v2<best){best=v2;for(int k=0;k<3;k++){bp[2*k]=cx[k][0];bp[2*k+1]=cx[k][1];bt[k]=t2[k];}}}
  for(int tr=0;tr<2&&s0==1&&!dead;tr++){if(tr==1){double mh=0;for(int k=0;k<3;k++)mh=mx(mh,mx(h[k][0],h[k][1]));if(mh>HM)break;nl++;
    for(int k=0;k<3;k++){int w=W3[k];double gsx=0,gsy=0;for(int p=0;p<NP;p++){double r=mx(R[k][p],1e-6),d1=tb(w,1,r),gx=d1*(cx[k][0]-PX[p])/r*h[k][0],gy=d1*(cx[k][1]-PY[p])/r*h[k][1];gsx+=gx;gsy+=gy;for(int j=0;j<4;j++)lpA[4*k+j][p]=A[k][p]+(j&1?gx:-gx)+(j&2?gy:-gy);}for(int j=0;j<4;j++)lpC[4*k+j]=cc[k]-(j&1?gsx:-gsx)-(j&2?gsy:-gsy);}
    if(lpn(lm)!=1)break;}
   double L=0,sc=0;for(int p=0;p<NP;p++){L+=lm[p]-2*lm[NP+p];sc+=lm[p]+lm[NP+p];}
   for(int k=0;k<3;k++){int w=W3[k];double rho=sqrt(h[k][0]*h[k][0]+h[k][1]*h[k][1]),F=0,gx=0,gy=0,hxx=0,hyy=0,hxy=0,ex=0,F0=0;
    for(int p=0;p<NP;p++){double q=s+lm[p]-lm[NP+p];if(q==0)continue;double r=R[k][p];F0+=q*A[k][p];
      if(r<2.5*rho||r<.02){double a=fabs(cx[k][0]-PX[p]),b=fabs(cx[k][1]-PY[p]);if(q>0){double u=mx(0,a-h[k][0]),z=mx(0,b-h[k][1]);F+=q*tb(w,0,sqrt(u*u+z*z));}else{double u=a+h[k][0],z=b+h[k][1];F+=q*tb(w,0,sqrt(u*u+z*z));}}
      else{double a=(cx[k][0]-PX[p])/r,b=(cx[k][1]-PY[p])/r,d1=tb(w,1,r),d2=tb(w,2,r),dr=d1/r;F+=q*A[k][p];gx+=q*d1*a;gy+=q*d1*b;hxx+=q*(d2*a*a+dr*b*b);hyy+=q*(d2*b*b+dr*a*a);hxy+=q*(d2-dr)*a*b;int i0=(int)((r-rho)*16),i1=(int)((r+rho)*16);i0=mx(i0,0);i1=mn(i1,NT/64-1);double m=0;for(int i=i0;i<=i1;i++)m=mx(m,M3[w][i]);ex+=fabs(q)*m;}}
    F+=fabs(gx)*h[k][0]+fabs(gy)*h[k][1]+.5*(mx(0,hxx)*h[k][0]*h[k][0]+mx(0,hyy)*h[k][1]*h[k][1])+fabs(hxy)*h[k][0]*h[k][1]+ex*rho*rho*rho/6;
    E[k]=mx(0,F-F0);double rc=(s?TOT[w]:0)-F-1e-6*(1+sc);if(rc<0)L+=TM*rc;}
   if(s==1&&L>=tg){dead=1;nb++;if(tr)nk++;}if(s==0&&L>1e-6*(1+sc)){dead=1;ninf++;}
   if(chk&&dead){printf("point excluded: status %d L %.6f\n",s,L);return 0;}}
  if(dead){V+=vol;continue;}
  double md=0;for(int k=0;k<3;k++)md=mx(md,mx(h[k][0],h[k][1]));if(md<2e-5){sm++;if(chk)break;continue;}
  int bk=0;double bv=-1;for(int k=0;k<3;k++){double e=E[k]+1e-9*mx(h[k][0],h[k][1]);if(e>bv&&mx(h[k][0],h[k][1])>2e-5){bv=e;bk=k;}}
  int i=h[bk][0]>=h[bk][1]?0:1;float m=(float)cx[bk][i];Bx y=x;y.lo[bk][i]=m;x.hi[bk][i]=m;
  if(chk){if(px[2*bk+i]>=m)st[ns++]=y;else st[ns++]=x;continue;}
  if(ns+2>cap){puts("stack full");return 1;}st[ns++]=y;st[ns++]=x;}
 fprintf(stderr,"movement LPs %ld closed %ld\n",nl,nk);printf("widths %d%d%d target %.5f %s nodes %ld bounded %ld infeasible %ld symmetric %ld small %ld left %ld volume %.8f best %.6f pos %.5f %.5f %.5f %.5f %.5f %.5f t %.5f %.5f %.5f %lds\n",W3[0],W3[1],W3[2],tg,(!ns&&!sm)?"PROVED":"UNFINISHED",nn,nb,ninf,nsym,sm,ns,V,best,bp[0],bp[1],bp[2],bp[3],bp[4],bp[5],bt[0],bt[1],bt[2],(long)(time(0)-t0));return 0;}
