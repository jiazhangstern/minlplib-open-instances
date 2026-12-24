// min sum w_ij |p_i-p_j|^2, |p_i-p_j|>=d_ij, p in boxes.  Branch on the direction of p_j-p_i; relaxation of {r>=d, angle in [a,b]} = cone + chord.  QP by Goldfarb-Idnani with warm start. usage: eq61 data thr threads tlimit
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#define N 16
#define NP 28
typedef struct {double x[N],f,J[N][N],R[N][N],u[N+1];int q;double al[NP],be[NP];char br[NP];} Node;
static double w[8][8],D[NP],bx[8],by[8],thr,EPS=1e-6;static int PI_[NP],PJ[NP];static double t0,TL;static atomic_int stopf;static atomic_long nodes,qps;
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static void givens(double a,double b,double*c,double*s){double h=hypot(a,b);if(h==0){*c=1;*s=0;}else{*c=a/h;*s=b/h;}}
static void dropc(Node*S,int l){int q=S->q;for(int j=l;j<q-1;j++){for(int i=0;i<=j+1;i++)S->R[i][j]=S->R[i][j+1];S->u[j]=S->u[j+1];}
  for(int j=l;j<q-1;j++){double c,s;givens(S->R[j][j],S->R[j+1][j],&c,&s);if(s!=0){for(int k=j;k<q-1;k++){double a=S->R[j][k],b=S->R[j+1][k];S->R[j][k]=c*a+s*b;S->R[j+1][k]=-s*a+c*b;}
    for(int k=0;k<N;k++){double a=S->J[k][j],b=S->J[k][j+1];S->J[k][j]=c*a+s*b;S->J[k][j+1]=-s*a+c*b;}}}
  S->q--;}
// sparse row: idx/val; returns 0 ok, 1 infeasible, 2 bound reached
static int addc(Node*S,const int*ix,const double*v,int nn,double b){double up=0;
  for(int it=0;it<200;it++){double s=-b;for(int k=0;k<nn;k++)s+=v[k]*S->x[ix[k]];if(s>=-1e-9&&it==0)return 0;
    double d[N];for(int j=0;j<N;j++){double a=0;for(int k=0;k<nn;k++)a+=S->J[ix[k]][j]*v[k];d[j]=a;}
    int q=S->q;double z[N]={0},r[N],zn=0;for(int j=q;j<N;j++)zn+=d[j]*d[j];for(int i=0;i<N;i++){double a=0;for(int j=q;j<N;j++)a+=S->J[i][j]*d[j];z[i]=a;}
    for(int i=q-1;i>=0;i--){double a=d[i];for(int j=i+1;j<q;j++)a-=S->R[i][j]*r[j];r[i]=a/S->R[i][i];}
    double t1=1e300;int l=-1;for(int j=0;j<q;j++)if(r[j]>1e-12){double t=S->u[j]/r[j];if(t<t1){t1=t;l=j;}}
    double t2=zn>1e-13?-s/zn:1e300;if(t2<0)t2=0;double t=t1<t2?t1:t2;if(t>=1e299)return 1;
    if(t2>=1e299){for(int j=0;j<q;j++)S->u[j]-=t*r[j];up+=t;dropc(S,l);continue;}
    for(int i=0;i<N;i++)S->x[i]+=t*z[i];S->f+=t*zn*(.5*t+up);for(int j=0;j<q;j++)S->u[j]-=t*r[j];up+=t;if(S->f>=thr)return 2;
    if(t==t2){for(int j=N-1;j>q;j--){double c,sn;givens(d[j-1],d[j],&c,&sn);if(sn==0)continue;d[j-1]=c*d[j-1]+sn*d[j];d[j]=0;for(int k=0;k<N;k++){double a=S->J[k][j-1],e=S->J[k][j];S->J[k][j-1]=c*a+sn*e;S->J[k][j]=-sn*a+c*e;}}
      if(fabs(d[q])<1e-12)return 1;for(int i=0;i<=q;i++)S->R[i][q]=d[i];S->u[q]=up;S->q++;return 0;}
    dropc(S,l);}
  return 3;}
// solve the node: add violated constraints until none; 0 = solved (value f), 1 = cut off
static int solve(Node*S){atomic_fetch_add(&qps,1);
  for(int it=0;it<400;it++){double wv=1e-8;int wi=-1,wt=0;
    for(int i=0;i<8;i++){double v;v=S->x[i]-bx[i];if(v>wv){wv=v;wi=i;wt=1;}v=-bx[i]-S->x[i];if(i==0)v=-S->x[i];if(v>wv){wv=v;wi=i;wt=2;}v=S->x[8+i]-by[i];if(v>wv){wv=v;wi=8+i;wt=1;}v=-by[i]-S->x[8+i];if(i==0)v=-S->x[8];if(v>wv){wv=v;wi=8+i;wt=2;}}
    for(int k=0;k<NP;k++)if(S->br[k]){int i=PI_[k],j=PJ[k];double dx=S->x[j]-S->x[i],dy=S->x[8+j]-S->x[8+i],a=S->al[k],b=S->be[k],m=.5*(a+b),h=.5*(b-a);double v=D[k]*cos(h)-cos(m)*dx-sin(m)*dy;if(v>wv){wv=v;wi=k;wt=3;}
      v=sin(a)*dx-cos(a)*dy;if(v>wv){wv=v;wi=k;wt=4;}v=-sin(b)*dx+cos(b)*dy;if(v>wv){wv=v;wi=k;wt=5;}}
    if(wi<0)return S->f>=thr;
    int ix[4];double v[4],b;int n;
    if(wt<=2){ix[0]=wi;v[0]=wt==1?-1:1;n=1;double B=wi<8?bx[wi]:by[wi-8];b=-B;if(wt==2&&(wi==0||wi==8))b=0;}
    else{int i=PI_[wi],j=PJ[wi];double a=S->al[wi],e=S->be[wi],m=.5*(a+e),h=.5*(e-a),cx,cy;if(wt==3){cx=cos(m);cy=sin(m);b=D[wi]*cos(h);}else if(wt==4){cx=-sin(a);cy=cos(a);b=0;}else{cx=sin(e);cy=-cos(e);b=0;}
      ix[0]=j;v[0]=cx;ix[1]=i;v[1]=-cx;ix[2]=8+j;v[2]=cy;ix[3]=8+i;v[3]=-cy;n=4;}
    int r=addc(S,ix,v,n,b);if(r==1||r==2)return 1;if(r==3){return 0;}}
  return 0;}
static double bestfeas=1e300,bestx[N];static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER;
// expand: chooses the pair by strong branching, writes surviving children to out (max 4); returns count, -1 if the relaxation is feasible for the original problem
static int expand(const Node*S,Node*out){double sc[NP];int nc=0,id[NP];
  for(int k=0;k<NP;k++){double dx=S->x[PJ[k]]-S->x[PI_[k]],dy=S->x[8+PJ[k]]-S->x[8+PI_[k]];double g=D[k]-hypot(dx,dy);if(g>1e-6){sc[nc]=g*(1+.15*w[PI_[k]][PJ[k]]);id[nc++]=k;}}
  if(!nc)return -1;for(int a=0;a<nc;a++)for(int b=a+1;b<nc;b++)if(sc[b]>sc[a]){double t=sc[a];sc[a]=sc[b];sc[b]=t;int q=id[a];id[a]=id[b];id[b]=q;}
  Node tmp[4];int bn=99;double bs=-1;int M=nc<5?nc:5;
  for(int c=0;c<M;c++){int k=id[c],nk=S->br[k]?2:4,cnt=0;double mn=1e300,sum=0;double a=S->al[k],b=S->be[k],cut=0;if(S->br[k]){double dx=S->x[PJ[k]]-S->x[PI_[k]],dy=S->x[8+PJ[k]]-S->x[8+PI_[k]],th=atan2(dy,dx);while(th<a-1e-9)th+=2*M_PI;while(th>b+1e-9&&th-2*M_PI>=a-1e-9)th-=2*M_PI;cut=th;double lo=a+.3*(b-a),hi=b-.3*(b-a);if(!(cut>lo))cut=lo;if(cut>hi)cut=hi;}
    Node tp[4];for(int e=0;e<nk;e++){tp[cnt]=*S;Node*T=&tp[cnt];T->br[k]=1;if(nk==4){T->al[k]=-M_PI/4+e*M_PI/2;T->be[k]=T->al[k]+M_PI/2;}else{T->al[k]=e?cut:a;T->be[k]=e?b:cut;}
      if(!solve(T)){double g=T->f-S->f;if(g<mn)mn=g;sum+=1/(g+1e-3*thr);cnt++;}}
    if(cnt==0)return 0;double score=1/sum;if(score>bs){bs=score;bn=cnt;memcpy(tmp,tp,cnt*sizeof(Node));}}
  memcpy(out,tmp,bn*sizeof(Node));for(int a=0;a<bn;a++)for(int b=a+1;b<bn;b++)if(out[b].f>out[a].f){Node t=out[a];out[a]=out[b];out[b]=t;}
  return bn;}
static void feas(const Node*S){pthread_mutex_lock(&mu);if(S->f<bestfeas){bestfeas=S->f;memcpy(bestx,S->x,sizeof bestx);printf("feasible relaxation point below thr: f=%.9f\n",S->f);fflush(stdout);}pthread_mutex_unlock(&mu);}
static Node*Q;static int nQ;static atomic_int nx;static atomic_int left_;
static void*work(void*a){Node*st=malloc(sizeof(Node)*4000);for(;;){int i=atomic_fetch_add(&nx,1);if(i>=nQ||atomic_load(&stopf))break;int top=0;st[top++]=Q[i];
    while(top){if(now()-t0>TL){atomic_store(&stopf,1);break;}Node S=st[--top];atomic_fetch_add(&nodes,1);int c=expand(&S,st+top);if(c<0)feas(&S);else top+=c;if(top>3900){printf("stack\n");atomic_store(&stopf,1);break;}}
    if(!atomic_load(&stopf))atomic_fetch_add(&left_,-1);if(i%200==0){printf("  %d/%d nodes %ld qps %ld %.0fs\n",i,nQ,(long)nodes,(long)qps,now()-t0);fflush(stdout);}}
  free(st);return 0;}
int main(int c,char**v){FILE*f=fopen(v[1],"r");thr=atof(v[2]);int nt=atoi(v[3]);TL=atof(v[4]);int k=0;double r2=0;for(int i=0;i<8;i++)for(int j=i+1;j<8;j++){double a,b;if(fscanf(f,"%lf %lf",&a,&b)!=2)return 1;w[i][j]=w[j][i]=a;D[k]=b;PI_[k]=i;PJ[k++]=j;}
  for(int i=0;i<8;i++){if(fscanf(f,"%lf %lf",&bx[i],&by[i])!=2)return 1;r2+=bx[i]*bx[i]+by[i]*by[i];}thr+=EPS*r2;printf("thr used %.6f\n",thr);t0=now();
  double G[N][N]={{0}};for(int i=0;i<8;i++)for(int j=0;j<8;j++)if(i!=j)for(int h=0;h<2;h++){G[h*8+i][h*8+i]+=2*w[i][j];G[h*8+i][h*8+j]-=2*w[i][j];}for(int i=0;i<N;i++)G[i][i]+=2*EPS;
  double L[N][N]={{0}};for(int j=0;j<N;j++){double a=G[j][j];for(int q=0;q<j;q++)a-=L[j][q]*L[j][q];L[j][j]=sqrt(a);for(int i=j+1;i<N;i++){double b=G[i][j];for(int q=0;q<j;q++)b-=L[i][q]*L[j][q];L[i][j]=b/L[j][j];}}
  Node R;memset(&R,0,sizeof R);for(int e=0;e<N;e++){double y[N]={0};for(int i=N-1;i>=0;i--){double a=(i==e);for(int q=i+1;q<N;q++)a-=L[q][i]*y[q];y[i]=a/L[i][i];}for(int i=0;i<N;i++)R.J[i][e]=y[i];}   // J=L^{-T}
  int cap=400000;Q=malloc(sizeof(Node)*(size_t)20000);nQ=0;Q[nQ++]=R;int want=c>5?atoi(v[5]):3000;while(nQ&&nQ<want){int b=0;for(int i=1;i<nQ;i++)if(Q[i].f<Q[b].f)b=i;Node S=Q[b];Q[b]=Q[--nQ];atomic_fetch_add(&nodes,1);int r=expand(&S,Q+nQ);if(r<0)feas(&S);else nQ+=r;}
  double lo=1e300;for(int i=0;i<nQ;i++)if(Q[i].f<lo)lo=Q[i].f;printf("frontier %d lowest bound %.4f  %.1fs\n",nQ,nQ?lo:thr,now()-t0);fflush(stdout);atomic_store(&left_,nQ);
  pthread_t T[64];for(int i=0;i<nt;i++)pthread_create(T+i,0,work,0);for(int i=0;i<nt;i++)pthread_join(T[i],0);printf("%s nodes %ld qps %ld left %d best feasible %.9f  %.0fs\n",atomic_load(&left_)==0?"DONE":"UNFINISHED",(long)nodes,(long)qps,(int)left_,bestfeas,now()-t0);
  if(bestfeas<1e299){printf("x");for(int i=0;i<N;i++)printf(" %.10f",bestx[i]);printf("\n");}}
