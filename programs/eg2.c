/* eg2: prove max_k (L_k - r_k(x)) >= ub on a box, r_k = c0+lin.x+sum_j C_j exp(-sum_i A_ji (x_i-Q_ji)^2), some x_i integer.
   Node bound: f_k = L_k-r_k; Taylor at the centre: value, gradient, exact centre Hessian (bounded over the box), remainder |3rd order| <= sum_j |C_j| h^3/6 * M with h^2=sum A r^2,
   M = sup |H3(s)| exp(-|u|^2) <= 3.905 (max of |8s^3-12s|e^{-s^2}) or (8R^3+12R)e^{-R^2} at R=dist to the box when R>=1.5 (that function decreases for R>=1.5).
   A row whose upper bound on the box is < ub cannot help any convex combination and is dropped for the whole subtree. usage: eg2 data ub threads seconds */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#define D 7
#define MR 32
#define NH 28
static int m,T[MR]; static double L[MR],c0[MR],lin[MR][D],*C[MR],(*A[MR])[D],(*Q[MR])[D]; static int isint[D]; static double ub,sc[D]; static int nb; static double (*BL)[D],(*BH)[D];
static atomic_int nxt,donec,stuck; static atomic_long tot,trow; static double tl,t0; static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER;
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static double SM=1e-9;
/* returns lower bound of max; updates active list */
static double node(const double*lo,const double*hi,int*act,int*na,double*smear){
  double c[D],r[D]; for(int i=0;i<D;i++){c[i]=.5*(lo[i]+hi[i]);r[i]=.5*(hi[i]-lo[i])*(1+1e-15);}
  double al[MR],be[MR][D]; int n=0,na0=*na,keep[MR]; double best=-1e300;
  for(int q=0;q<na0;q++){ int k=act[q]; double v=c0[k],g[D],H[D][D]; memset(H,0,sizeof H); double rem=0,vl=c0[k],vh=c0[k]; for(int i=0;i<D;i++){g[i]=lin[k][i];v+=lin[k][i]*c[i];double a=fabs(lin[k][i])*r[i];vl+=lin[k][i]*c[i]-a;vh+=lin[k][i]*c[i]+a;}
    for(int j=0;j<T[k];j++){ const double*a=A[k][j],*p=Q[k][j]; double s=0,h2=0,mn=0,mx=0,u[D]; for(int i=0;i<D;i++){double d=c[i]-p[i],z=fabs(d),w=z-r[i];if(w<0)w=0;s+=a[i]*d*d;mn+=a[i]*w*w;w=z+r[i];mx+=a[i]*w*w;h2+=a[i]*r[i]*r[i];u[i]=2*a[i]*d;}
      double co=C[k][j],ac=fabs(co),R=sqrt(mn); double M=3.905; double emn=1; if(mn>0){emn=exp(-mn);} if(R>=1.5){double t=(8*R*R*R+12*R)*emn;if(t<M)M=t;}
      rem+=ac*h2*sqrt(h2)/6*M; double e=co*exp(-s),emx=exp(-mx); if(co>0){vh+=co*emn;vl+=co*emx;}else{vh+=co*emx;vl+=co*emn;}
      v+=e; for(int i=0;i<D;i++){g[i]-=e*u[i]; double t=e*u[i]; for(int l=0;l<=i;l++)H[i][l]+=t*u[l]; H[i][i]-=2*a[i]*e;} }
    /* f=L-r: f = (L-v) - g.d - .5 d'Hd +- rem */
    double qlo=0,qhi=0,gr=0; for(int i=0;i<D;i++){double t=.5*H[i][i]*r[i]*r[i]; if(t>0)qhi+=t;else qlo+=t; for(int l=0;l<i;l++){t=fabs(H[i][l])*r[i]*r[l];qhi+=t;qlo-=t;} gr+=fabs(g[i])*r[i];}
    double fu=L[k]-v+gr-qlo+rem, fl=L[k]-v-gr-qhi-rem; if(L[k]-vl<fu)fu=L[k]-vl; if(L[k]-vh>fl)fl=L[k]-vh; if(fl>best)best=fl; if(fu<ub-SM)continue;
    al[n]=L[k]-v-qhi-rem; for(int i=0;i<D;i++)be[n][i]=-g[i]; keep[n]=k; n++; }
  best-=SM; if(best>=ub){return best;}
  for(int q=0;q<n;q++)act[q]=keep[q]; *na=n; for(int i=0;i<D;i++)smear[i]=0;
  if(!n)return -1e300;
  int k=0; for(int q=1;q<n;q++)if(al[q]>al[k])k=q; double s0=al[k],g[D]; memcpy(g,be[k],sizeof g);
  for(int it=0;it<40;it++){ double d[D],cur=s0; for(int i=0;i<D;i++){d[i]=fabs(g[i])>1e-12?(g[i]>0?-r[i]:r[i]):0;cur-=r[i]*fabs(g[i]);} if(cur-SM>best)best=cur-SM;
    double bv=-1e300;int kb=0; for(int q=0;q<n;q++){double z=al[q];for(int i=0;i<D;i++)z+=be[q][i]*d[i];if(z>bv){bv=z;kb=q;}} if(bv<=cur+1e-7||best>=ub||bv<ub)break;
    double tb=0,vb=cur; for(int i=0;i<D;i++){double h=be[kb][i]-g[i];if(h!=0){double t=-g[i]/h;if(t>0&&t<1){double z=(1-t)*s0+t*al[kb];for(int l=0;l<D;l++)z-=r[l]*fabs((1-t)*g[l]+t*be[kb][l]);if(z>vb){vb=z;tb=t;}}}}
    if(tb==0)tb=1./(it+3); s0=(1-tb)*s0+tb*al[kb]; for(int i=0;i<D;i++)g[i]=(1-tb)*g[i]+tb*be[kb][i]; }
  for(int q=0;q<n;q++)for(int i=0;i<D;i++){double t=fabs(be[q][i])*r[i];if(t>smear[i])smear[i]=t;}
  return best; }
typedef struct{double lo[D],hi[D];int act[MR],na,dep;}Nd;
static void*work(void*a){ Nd*S=malloc(sizeof(Nd)*3000); (void)a; for(;;){ int b=atomic_fetch_add(&nxt,1); if(b>=nb||now()-t0>tl||atomic_load(&stuck))break; int n=1; long cnt=0,rw=0; memcpy(S[0].lo,BL[b],sizeof(double)*D);memcpy(S[0].hi,BH[b],sizeof(double)*D);S[0].na=m;S[0].dep=0;for(int k=0;k<m;k++)S[0].act[k]=k; int bad=0;
    while(n){ n--; Nd c=S[n]; cnt++; rw+=c.na; double sm[D]; double v=node(c.lo,c.hi,c.act,&c.na,sm); if(v>=ub)continue; int bi=-1;double bw=-1,ws=0; for(int i=0;i<D;i++){double w=(c.hi[i]-c.lo[i])*sc[i];if(w>ws)ws=w;} 
      for(int i=0;i<D;i++){double w=(c.hi[i]-c.lo[i])*sc[i];if(w<=0)continue;double t=(c.dep%4==3||c.na==0)?w:sm[i]+1e-9*w; if(w<ws*.02)t*=1e-6; if(t>bw){bw=t;bi=i;}}
      if(ws<1e-6||bi<0){ pthread_mutex_lock(&mu); if(!atomic_load(&stuck)){printf("STUCK bound %.9f rows %d at",v,c.na);for(int i=0;i<D;i++)printf(" %.8f",.5*(c.lo[i]+c.hi[i]));puts("");fflush(stdout);} atomic_fetch_add(&stuck,1); pthread_mutex_unlock(&mu); bad=1;break; }
      if((cnt&4095)==0&&now()-t0>tl){bad=1;break;}
      c.dep++; S[n]=c;S[n+1]=c; double z=.5*(c.lo[bi]+c.hi[bi]); if(isint[bi]){z=floor(z);S[n].hi[bi]=z;S[n+1].lo[bi]=z+1;}else{S[n].hi[bi]=z;S[n+1].lo[bi]=z;} n+=2; if(n>2990){bad=1;atomic_fetch_add(&stuck,1);break;} }
    atomic_fetch_add(&tot,cnt);atomic_fetch_add(&trow,rw); if(!bad){int d=atomic_fetch_add(&donec,1)+1; if(d%256==0){printf("  done %d/%d nodes %ld rows/node %.1f %.0fs\n",d,nb,atomic_load(&tot),(double)atomic_load(&trow)/atomic_load(&tot),now()-t0);fflush(stdout);}} }
  free(S); return 0; }
int main(int ac,char**av){ FILE*f=fopen(av[1],"rb"); ub=atof(av[2]); int nt=atoi(av[3]); tl=atof(av[4]); int hd[2]; if(fread(hd,4,2,f)!=2)return 1; m=hd[0]; if(hd[1]!=D||m>MR)return 2; double t[D],lo[D],hi[D]; 
  #define RD(p,n) if(fread(p,8,n,f)!=(size_t)(n))return 3
  RD(lo,D);RD(hi,D);RD(t,D); for(int i=0;i<D;i++){isint[i]=t[i]>.5;sc[i]=1/(hi[i]-lo[i]);}
  for(int k=0;k<m;k++){ double h[3]; RD(h,3); T[k]=(int)h[0];L[k]=h[1];c0[k]=h[2]; RD(lin[k],D); C[k]=malloc(8*T[k]);A[k]=malloc(8*D*T[k]);Q[k]=malloc(8*D*T[k]); RD(C[k],T[k]);RD(A[k],T[k]*D);RD(Q[k],T[k]*D); }
  if(ac>5){ /* print node bounds for boxes read from stdin (test) */ Nd c; while(1){int ok=1;for(int i=0;i<D;i++)ok&=scanf("%lf",c.lo+i)==1;for(int i=0;i<D;i++)ok&=scanf("%lf",c.hi+i)==1;if(!ok)break;c.na=m;for(int k=0;k<m;k++)c.act[k]=k;double s[D];double v=node(c.lo,c.hi,c.act,&c.na,s);printf("%.12g %d",v,c.na);for(int q=0;q<c.na;q++)printf(" %d",c.act[q]);puts("");}return 0;}
  int cap=1<<14; BL=malloc(sizeof(double)*D*2*cap);BH=malloc(sizeof(double)*D*2*cap); memcpy(BL[0],lo,sizeof lo);memcpy(BH[0],hi,sizeof hi);nb=1; while(nb<4096){int n0=nb;for(int q=0;q<n0;q++){int bi=0;double bw=-1;for(int i=0;i<D;i++){double w=(BH[q][i]-BL[q][i])*sc[i];if(w>bw){bw=w;bi=i;}} memcpy(BL[nb],BL[q],sizeof lo);memcpy(BH[nb],BH[q],sizeof lo);double z=.5*(BL[q][bi]+BH[q][bi]);if(isint[bi]){z=floor(z);BH[q][bi]=z;BL[nb][bi]=z+1;}else{BH[q][bi]=z;BL[nb][bi]=z;}nb++;}}
  srand(1); for(int i=nb-1;i>0;i--){int j=rand()%(i+1);double q[D];memcpy(q,BL[i],sizeof q);memcpy(BL[i],BL[j],sizeof q);memcpy(BL[j],q,sizeof q);memcpy(q,BH[i],sizeof q);memcpy(BH[i],BH[j],sizeof q);memcpy(BH[j],q,sizeof q);}
  t0=now(); pthread_t th[64]; for(int i=0;i<nt;i++)pthread_create(th+i,0,work,0); for(int i=0;i<nt;i++)pthread_join(th[i],0);
  printf("RESULT ub %.9f done %d/%d stuck %d nodes %ld %.0fs %s\n",ub,atomic_load(&donec),nb,atomic_load(&stuck),atomic_load(&tot),now()-t0,atomic_load(&donec)==nb&&!atomic_load(&stuck)?"PROVED":"incomplete"); }
