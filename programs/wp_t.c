// wp: wastepaper cells as absorbing chains. cell i sends share r^a[i] (fibre) / r^b[i] (sticky) to its reject target R[i], the rest to its accept target A[i].
// minimise sticky reaching reject-out subject to fibre reaching accept-out <= Fmax.  Unassigned targets count as 0 for both (best case).
// bounds: smallest solution of h = min_q (q h(R)+(1-q) h(A)); any h with h<=T(h) starting from 0 is a valid lower bound.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#define M 8
static int n; static double ea[M],eb[M],rl=.1,rh=.9,Smax,Fmax,cap; static int NT; static double TL; static time_t T0; static volatile int stop=0; static double chk[M]; static int cA[M],cR[M],cs=-1; static long wrong=0,tested=0; static int follow=0;
typedef struct{int s; signed char A[M],R[M]; double lo[M],hi[M];} Nd;
enum{WILD=-1,OUT=100};
// lower bound of absorption: kind 0 sticky into reject-out, kind 1 fibre into accept-out
static double lbnd(const Nd*x,int kind,const double*pl,const double*ph){
  double h[M]={0}; int reach[M]={0},st[M],k=0,ord[M],m=0; st[k++]=x->s; reach[x->s]=1; while(k){int i=st[--k]; ord[m++]=i; int t[2]={x->A[i],x->R[i]}; for(int c=0;c<2;c++) if(t[c]>=0&&t[c]<n&&!reach[t[c]]) reach[t[c]]=1,st[k++]=t[c];}
  double pol[M]; for(int i=0;i<n;i++) pol[i]=kind?ph[i]:pl[i];
  #define VA(i) (x->A[i]==OUT?(kind?1.:0.):x->A[i]==WILD?0.:h[(int)x->A[i]])
  #define VR(i) (x->R[i]==OUT?(kind?0.:1.):x->R[i]==WILD?0.:h[(int)x->R[i]])
  for(int it=0;it<12;it++){ // policy iteration by elimination
    double a[M][M+1]; for(int u=0;u<m;u++){int i=ord[u]; for(int v=0;v<=m;v++)a[u][v]=0; a[u][u]=1; double q=pol[i]; double w[2]={1-q,q}; int t[2]={x->A[i],x->R[i]}; for(int c=0;c<2;c++){ if(t[c]==OUT){ if((c==0)==(kind==1)) a[u][m]+=w[c]; } else if(t[c]!=WILD){ for(int v=0;v<m;v++) if(ord[v]==t[c]) a[u][v]-=w[c]; } } }
    for(int u=0;u<m;u++){ double p=a[u][u]; if(p<1e-13){ // closed loop: probability 0
        for(int i=0;i<n;i++)h[i]=0; goto it2; }
      for(int v=u;v<=m;v++)a[u][v]/=p; for(int w=0;w<m;w++) if(w!=u&&a[w][u]!=0){double f=a[w][u]; for(int v=u;v<=m;v++)a[w][v]-=f*a[u][v];} }
    for(int u=0;u<m;u++)h[ord[u]]=a[u][m]; int ch=0; for(int u=0;u<m;u++){int i=ord[u]; double d=VR(i)-VA(i); double q=d>0?pl[i]:ph[i]; if(q!=pol[i]&&fabs(d)>1e-15)pol[i]=q,ch=1;} if(!ch)break; }
  it2:; // make it a certified sub-solution: shrink, then monotone sweeps from a verified start
  double g[M]; for(int i=0;i<n;i++)g[i]=h[i]>0?h[i]*(1-1e-11):0; int ok=1; memcpy(h,g,sizeof h); for(int u=0;u<m;u++){int i=ord[u]; double A=VA(i),R=VR(i); double t=fmin(pl[i]*R+(1-pl[i])*A,ph[i]*R+(1-ph[i])*A); if(h[i]>t*(1+1e-14))ok=0;}
  if(!ok){ memset(h,0,sizeof h); for(int it=0;it<60;it++)for(int u=m-1;u>=0;u--){int i=ord[u]; double A=VA(i),R=VR(i); h[i]=fmin(pl[i]*R+(1-pl[i])*A,ph[i]*R+(1-ph[i])*A)*(1-1e-15);} }
  return h[x->s];
}
// lower bound on the expected number of visits (flow cap): visits of the start cell or any cell -> only used when cap>0
// a reached cell with no way to an outlet (or to an unassigned target) traps material: no steady flow exists
static int trap(const Nd*x){ int reach[M]={0},st[M],k=0; st[k++]=x->s; reach[x->s]=1; while(k){int i=st[--k]; int t[2]={x->A[i],x->R[i]}; for(int c=0;c<2;c++) if(t[c]>=0&&t[c]<n&&!reach[t[c]]) reach[t[c]]=1,st[k++]=t[c];}
  int out[M]={0},ch=1; while(ch){ch=0; for(int i=0;i<n;i++) if(reach[i]&&!out[i]){ int t[2]={x->A[i],x->R[i]}; for(int c=0;c<2;c++) if(t[c]==WILD||t[c]==OUT||out[(int)t[c]]){out[i]=1;ch=1;break;} }} for(int i=0;i<n;i++) if(reach[i]&&!out[i])return 1; return 0; }
static int prune(const Nd*x){ if(trap(x))return 3; double pl[M],ph[M],ql[M],qh[M]; for(int i=0;i<n;i++){pl[i]=pow(x->lo[i],ea[i])*(1-1e-14);ph[i]=pow(x->hi[i],ea[i])*(1+1e-14);ql[i]=pow(x->lo[i],eb[i])*(1-1e-14);qh[i]=pow(x->hi[i],eb[i])*(1+1e-14);}
  if(lbnd(x,1,pl,ph)>Fmax) return 1; if(lbnd(x,0,ql,qh)>=Smax) return 2; return 0; }
static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER; static Nd*Q; static long nq=0,cq=0; static int busy=0; static long nodes=0,topo=0,small=0; static double wmin=1e-7;
static int next_out(const Nd*x,int*cell,int*which){ int reach[M]={0},st[M],k=0; st[k++]=x->s; reach[x->s]=1; int head=0; while(head<k){int i=st[head++]; if(x->R[i]==WILD){*cell=i;*which=1;return 1;} if(x->A[i]==WILD){*cell=i;*which=0;return 1;} int t[2]={x->R[i],x->A[i]}; for(int c=0;c<2;c++) if(t[c]<n&&!reach[t[c]])reach[t[c]]=1,st[k++]=t[c];} return 0; }
static int holds(const Nd*x){ if(cs<0)return 0; if(x->s!=cs)return 0; for(int i=0;i<n;i++){ if(x->A[i]!=WILD&&x->A[i]!=cA[i])return 0; if(x->R[i]!=WILD&&x->R[i]!=cR[i])return 0; if(chk[i]<x->lo[i]||chk[i]>x->hi[i])return 0;} return 1; }
static int split(const Nd*x,Nd*o){ int i,w; if(next_out(x,&i,&w)){ int c=0; for(int t=0;t<=n;t++){ o[c]=*x; signed char v=t==n?OUT:t; if(w)o[c].R[i]=v; else o[c].A[i]=v; if(w==0&&x->R[i]==i&&v==i)continue; c++; } return c; }
  int reach[M]={0},st[M],k=0; st[k++]=x->s; reach[x->s]=1; while(k){int j=st[--k]; int t[2]={x->A[j],x->R[j]}; for(int c=0;c<2;c++) if(t[c]<n&&t[c]>=0&&!reach[t[c]])reach[t[c]]=1,st[k++]=t[c];}
  double b=-1; int bi=0; for(int j=0;j<n;j++) if(reach[j]){ double v=pow(x->hi[j],eb[j])/pow(x->lo[j],eb[j])-1; if(v>b)b=v,bi=j; }
  if(b<wmin) return -1; o[0]=o[1]=*x; double m=sqrt(x->lo[bi]*x->hi[bi]); o[0].hi[bi]=m; o[1].lo[bi]=m; return 2; }
static void*work(void*z){ Nd*st=malloc(sizeof(Nd)*4000),o[M+2]; long nn=0,tt=0,ss=0; 
  for(;;){ pthread_mutex_lock(&mu); while(nq==0){ if(busy==0||stop){pthread_mutex_unlock(&mu); goto end;} pthread_mutex_unlock(&mu); struct timespec t={0,200000}; nanosleep(&t,0); pthread_mutex_lock(&mu);} Nd x=Q[--nq]; busy++; pthread_mutex_unlock(&mu);
    int k=0; st[k++]=x; long c0=nn; while(k){ x=st[--k]; nn++; int p=prune(&x); if(holds(&x)){__sync_fetch_and_add(&tested,1); if(p){__sync_fetch_and_add(&wrong,1); if(follow)fprintf(stderr,"RULE %d\n",p);} } if(p)continue; int c=split(&x,o); if(c<0){ss++; if(ss<400){pthread_mutex_lock(&mu); printf("SMALL %d",x.s); for(int i=0;i<n;i++)printf(" %d",x.A[i]); for(int i=0;i<n;i++)printf(" %d",x.R[i]); for(int i=0;i<n;i++)printf(" %.9f",x.lo[i]); printf("\n"); pthread_mutex_unlock(&mu);} continue;} for(int i=0;i<c;i++) if(!follow||holds(o+i)) st[k++]=o[i];
      if(nn-c0>20000&&k>1){ c0=nn; pthread_mutex_lock(&mu); int g=k/2; while(nq+g>=cq){cq=cq?2*cq:1024;Q=realloc(Q,cq*sizeof(Nd));} for(int i=0;i<g;i++)Q[nq++]=st[i]; memmove(st,st+g,(k-g)*sizeof(Nd)); k-=g; if(time(0)-T0>TL)stop=1; pthread_mutex_unlock(&mu);} if(stop)break; }
    pthread_mutex_lock(&mu); busy--; pthread_mutex_unlock(&mu); if(stop)break; }
  end: __sync_fetch_and_add(&nodes,nn); __sync_fetch_and_add(&small,ss); free(st); return 0; }
int main(int c,char**v){ // n Smax Fmax TL threads  a.. b..  [s A.. R.. r..]
  int k=1; n=atoi(v[k++]); Smax=atof(v[k++]); Fmax=atof(v[k++]); TL=atof(v[k++]); NT=atoi(v[k++]); for(int i=0;i<n;i++)ea[i]=atof(v[k++]); for(int i=0;i<n;i++)eb[i]=atof(v[k++]); if(k<c){cs=atoi(v[k++]); for(int i=0;i<n;i++)cA[i]=atoi(v[k++]); for(int i=0;i<n;i++)cR[i]=atoi(v[k++]); for(int i=0;i<n;i++)chk[i]=atof(v[k++]);}
  follow=getenv("FOLLOW")!=0; T0=time(0); cq=1024; Q=malloc(cq*sizeof(Nd)); for(int s=0;s<n;s++){Nd x; x.s=s; for(int i=0;i<M;i++)x.A[i]=x.R[i]=WILD,x.lo[i]=rl,x.hi[i]=rh; Q[nq++]=x;}
  pthread_t th[64]; for(int i=0;i<NT;i++)pthread_create(th+i,0,work,0); for(int i=0;i<NT;i++)pthread_join(th[i],0);
  printf("RESULT n %d Smax %.12g nodes %ld small boxes left %ld %s time %lds | listed point: nodes containing it %ld, excluded %ld\n",n,Smax,nodes,small,stop?"STOPPED":"COMPLETE",(long)(time(0)-T0),tested,wrong); }
