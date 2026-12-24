/* no w in simplex (5 assets) with >=180 of 200 scenarios F_s(w)=sum_j (q_j-t) D_js(w) <= 100 and >=180 of 200 with ln G_1s(w) >= 0, for fixed t.
   ln(1+a.w) is concave => tangent upper bound; D_js=exp(-sum ln) convex => tangent lower bound of F_s, minimised exactly over box /\ simplex. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#define S 200
#define K 10
#define W 15
#define A 5
static double a[S][K][W][A],q[K],t; static int need;
static double minlin(const double*g,const double*l,const double*u){ int o[A]; for(int i=0;i<A;i++)o[i]=i; for(int i=0;i<A;i++)for(int j=i+1;j<A;j++)if(g[o[j]]<g[o[i]]){int x=o[i];o[i]=o[j];o[j]=x;} double r=1,v=0; for(int i=0;i<A;i++){r-=l[i];v+=g[i]*l[i];} for(int i=0;i<A&&r>0;i++){double d=u[o[i]]-l[o[i]]; if(d>r)d=r; v+=g[o[i]]*d; r-=d;} return v; }
static void ev(int s,const double*w,double*F,double*g,double*L1,double*g1){ double L=0,gl[A]={0}; *F=0; for(int i=0;i<A;i++)g[i]=0; for(int j=0;j<K;j++){ for(int k=0;k<W;k++){ const double*c=a[s][j][k]; double x=1; for(int i=0;i<A;i++)x+=c[i]*w[i]; L+=log(x); for(int i=0;i<A;i++)gl[i]+=c[i]/x; } if(j==0){*L1=L;memcpy(g1,gl,sizeof gl);} double D=(q[j]-t)*exp(-L); *F+=D; for(int i=0;i<A;i++)g[i]-=D*gl[i]; } }
typedef struct{double l[A],u[A];int dep;}box; static box*st; static long top,cap,cnt,cmax; static int busy,fail; static double wm=9; static pthread_mutex_t mx=PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv=PTHREAD_COND_INITIALIZER;
static int tight(box*b){ double sl=0,su=0; for(int i=0;i<A;i++){sl+=b->l[i];su+=b->u[i];} if(sl>1+1e-12||su<1-1e-12) return 0; for(int i=0;i<A;i++){ double u=1-(sl-b->l[i])+1e-15,l=1-(su-b->u[i])-1e-15; if(u<b->u[i])b->u[i]=u; if(l>b->l[i])b->l[i]=l; } return 1; }
static int prune(const box*b,int*br){ double c[A],z=0; for(int i=0;i<A;i++){c[i]=.5*(b->l[i]+b->u[i]);z+=c[i];} /* project centre to sum 1 inside the box */ double d=1-z; for(int i=0;i<A;i++){ double r=d>0?b->u[i]-c[i]:c[i]-b->l[i],tot=0; for(int k=0;k<A;k++)tot+=d>0?b->u[k]-.5*(b->l[k]+b->u[k]):.5*(b->l[k]+b->u[k])-b->l[k]; if(tot>0)c[i]+=d*r/tot; }
  int n1=0,n2=0; double sc[A]={0}; for(int s=0;s<S;s++){ double F,g[A],L,h[A]; ev(s,c,&F,g,&L,h); double gc=0,hc=0; for(int i=0;i<A;i++){gc+=g[i]*c[i];hc-=h[i]*c[i];h[i]=-h[i];} double lo=F-gc+minlin(g,b->l,b->u); if(lo>100+1e-7) n1++; double l2=-L-hc+minlin(h,b->l,b->u); if(l2>1e-9) n2++; double m=0; for(int i=0;i<A;i++)m+=g[i]/A; if(fabs(F-100)<fabs(lo-F)*2) for(int i=0;i<A;i++)sc[i]+=fabs(g[i]-m)*(b->u[i]-b->l[i]); }
  int k=0; double w=-1; for(int i=0;i<A;i++){ double v=(sc[i]+1e-9)*(b->u[i]-b->l[i]>0); v=v+1e-3*(b->u[i]-b->l[i]); if(v>w){w=v;k=i;} } *br=k; return n1>S-need||n2>S-need; }
static void*work(void*_){ pthread_mutex_lock(&mx); for(;;){ while(!top&&busy&&!fail)pthread_cond_wait(&cv,&mx); if(fail||(!top&&!busy)){pthread_cond_broadcast(&cv);break;} box b=st[--top]; busy++; cnt++; if(cnt%100000==0)fprintf(stderr,"boxes %ld stack %ld depth %d\n",cnt,top,b.dep); pthread_mutex_unlock(&mx); int k,p=!tight(&b)||prune(&b,&k); pthread_mutex_lock(&mx); if(!p){ double w=b.u[k]-b.l[k]; if(w<wm)wm=w; if(w<1e-9||cnt>cmax)fail=1; else{ if(top+2>cap){cap*=2;st=realloc(st,cap*sizeof(box));} double m=.5*(b.l[k]+b.u[k]); box c=b; c.dep++; c.u[k]=m; st[top++]=c; c=b;c.dep++; c.l[k]=m; st[top++]=c; } } busy--; pthread_cond_broadcast(&cv);} pthread_mutex_unlock(&mx); return 0; }
int main(int ac,char**av){ FILE*f=fopen(av[1],"r"); int T=atoi(av[2]); t=atof(av[3]); cmax=atol(av[4]); if(fscanf(f,"%d",&need)!=1)return 1; for(int j=0;j<K;j++)if(fscanf(f,"%lf",q+j)!=1)return 1; for(int s=0;s<S;s++)for(int j=0;j<K;j++)for(int k=0;k<W;k++)for(int i=0;i<A;i++)if(fscanf(f,"%lf",&a[s][j][k][i])!=1)return 1; for(int j=0;j<K;j++)if(q[j]<=t)return 2;
  if(ac>5){ double w[A]; for(int i=0;i<A;i++)w[i]=atof(av[5+i]); int n1=0,n2=0; for(int s=0;s<S;s++){double F,g[A],L,h[A]; ev(s,w,&F,g,&L,h); n1+=F<=100+1e-9; n2+=L>=-1e-12; } printf("%d %d\n",n1,n2); return 0; }
  cap=1<<16; st=malloc(cap*sizeof(box)); box b; for(int i=0;i<A;i++){b.l[i]=0;b.u[i]=1;} b.dep=0; st[top++]=b; pthread_t th[64]; for(int i=0;i<T;i++)pthread_create(th+i,0,work,0); for(int i=0;i<T;i++)pthread_join(th[i],0); printf("%s t %.12f boxes %ld smallest width %.2e\n",fail?"FAILED":"PROVED",t,cnt,wm); return 0; }
