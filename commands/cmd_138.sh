# recorded: kport40
cd . && cat > kport.c <<'EOF'
/* min  c*sum sqrt(V_k) + f*#used,  product i needs integer batches n_ik (<=ub) with  sum_k n_ik*phi*V_k in [D_i,2D_i], phi in [.4,1], sum_i n_ik<=28.
   Box [lo,hi] of sizes: relaxation uses hi for coverage, lo for the minimum fill.  DP over products, state (used1,used2)->min used3.  Units: doubles with 1e-9 relative slack in favour of feasibility. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#define M 29
static int n,ub[64][3]; static double D[64],Ds[64],c,f,UB,thr,Lo[3],Hi[3];
static int feas(const double*lo,const double*hi,int(*sol)[3]){ static __thread signed char tr1[64][M*M],tr2[64][M*M],tr3[64][M*M]; int A[M*M],B[M*M]; for(int i=0;i<M*M;i++)A[i]=99; A[0]=0;
  for(int i=0;i<n;i++){ int o[M*M][3],no=0; double need=D[i]*(1-1e-9),mx=Ds[i]*(1+1e-9)/.4; for(int a=0;a<=ub[i][0];a++){ if(a&&hi[0]<=0)break; if(a*lo[0]>mx)break; for(int b=0;b<=ub[i][1];b++){ if(b&&hi[1]<=0)break; if(a*lo[0]+b*lo[1]>mx)break; double r=need-a*hi[0]-b*hi[1]; int k=0; if(r>0){ if(hi[2]<=0)continue; k=(int)ceil(r/hi[2]-1e-12); } if(k>ub[i][2]||k>28) continue; if(a*lo[0]+b*lo[1]+k*lo[2]>mx) continue; int dom=0; for(int q=0;q<no&&!dom;q++) if(o[q][0]<=a&&o[q][1]<=b&&o[q][2]<=k) dom=1; if(dom) continue; o[no][0]=a;o[no][1]=b;o[no][2]=k;no++; if(k==0) break; } }
    if(!no) return 0; for(int s=0;s<M*M;s++)B[s]=99; int any=0; for(int a=0;a<M;a++) for(int b=0;b<M;b++){ int v=A[a*M+b]; if(v>28) continue; for(int q=0;q<no;q++){ int x=a+o[q][0],y=b+o[q][1],z=v+o[q][2]; if(x>28||y>28||z>28) continue; any=1; if(z<B[x*M+y]){B[x*M+y]=z; if(sol){tr1[i][x*M+y]=o[q][0];tr2[i][x*M+y]=o[q][1];tr3[i][x*M+y]=o[q][2];}} } } if(!any) return 0; memcpy(A,B,sizeof A); }
  int bs=-1; for(int s=0;s<M*M;s++) if(A[s]<=28){bs=s;break;} if(bs<0) return 0; if(sol) for(int i=n-1;i>=0;i--){ sol[i][0]=tr1[i][bs];sol[i][1]=tr2[i][bs];sol[i][2]=tr3[i][bs]; bs-=sol[i][0]*M+sol[i][1]; } return 1; }
typedef struct{double l[3],h[3];}box; static box*st; static long top,cap,cnt,dpc,cmax; static int busy,fail; static pthread_mutex_t mx=PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv=PTHREAD_COND_INITIALIZER; static double wmin=1e9;
static double cost(const double*v){double s=0;for(int k=0;k<3;k++) if(v[k]>0) s+=c*sqrt(v[k])+f; return s;}
static void*work(void*_){ pthread_mutex_lock(&mx); for(;;){ while(!top&&busy&&!fail) pthread_cond_wait(&cv,&mx); if(fail||(!top&&!busy)){pthread_cond_broadcast(&cv);break;} box b=st[--top]; busy++; cnt++; pthread_mutex_unlock(&mx); int pr=cost(b.l)>=thr,dp=0; if(!pr){dp=1; for(int k=0;k<3;k++) if(b.l[k]>0){ double r=thr-cost(b.l)+c*sqrt(b.l[k]); double m=r/c; m=m*m*(1+1e-12); if(m<b.h[k]) b.h[k]=m; } pr=!feas(b.l,b.h,0);} 
    pthread_mutex_lock(&mx); dpc+=dp; if(!pr){ int k=-1; double w=-1; for(int j=0;j<3;j++) if(b.h[j]>0){ double q=sqrt(b.h[j])-sqrt(b.l[j]); if(q>w){w=q;k=j;} } if(w<wmin)wmin=w; if(w<1e-7||cnt>cmax){ fail=1; fprintf(stderr,"stuck box %.9f %.9f %.9f .. %.9f %.9f %.9f\n",b.l[0],b.l[1],b.l[2],b.h[0],b.h[1],b.h[2]); } else { double m=.5*(b.l[k]+b.h[k]); if(top+2>cap){cap*=2;st=realloc(st,cap*sizeof(box));} box q=b; q.h[k]=m; st[top++]=q; q=b; q.l[k]=m; st[top++]=q; } } busy--; pthread_cond_broadcast(&cv); } pthread_mutex_unlock(&mx); return 0; }
int main(int ac,char**av){ FILE*g=fopen(av[1],"r"); int T=atoi(av[2]); double rel=atof(av[3]); cmax=atol(av[4]); if(fscanf(g,"%d%lf%lf%lf",&n,&c,&f,&UB)!=4) return 1; for(int k=0;k<3;k++) if(fscanf(g,"%lf%lf",Lo+k,Hi+k)!=2) return 1; for(int i=0;i<n;i++) if(fscanf(g,"%lf%lf%d%d%d",D+i,Ds+i,ub[i],ub[i]+1,ub[i]+2)!=5) return 1;
  thr=UB*(1-rel); if(ac>5){ double v[3]; for(int k=0;k<3;k++) v[k]=atof(av[5+k]); int s[64][3]; int r=feas(v,v,s); printf("feasible %d cost %.9f\n",r,cost(v)); if(r) for(int i=0;i<n;i++) printf("%d %d %d\n",s[i][0],s[i][1],s[i][2]); return 0; }
  cap=1<<16; st=malloc(cap*sizeof(box)); for(int m=1;m<8;m++){ box b; for(int k=0;k<3;k++){ b.l[k]=m>>k&1?Lo[k]:0; b.h[k]=m>>k&1?Hi[k]:0; } st[top++]=b; } pthread_t t[64]; for(int i=0;i<T;i++)pthread_create(t+i,0,work,0); for(int i=0;i<T;i++)pthread_join(t[i],0); printf("%s boxes %ld dp %ld smallest sqrt-width split %.2e bound %.12f\n",fail?"FAILED":"PROVED",cnt,dpc,wmin,thr); return 0; }
EOF
cat > kport.py <<'EOF'
import sys,subprocess; from nl import *; from show import *; from ledger import rec; import numpy as np
nm=sys.argv[1]; P=read(nm); nz=lambda k:{j:c for j,c in P.J[k].items() if c}; X=np.array(min([solx(P,q) for q in readsol(nm).values()],key=lambda x:objective(P,x))); N=37; rng=np.random.default_rng(0)
D=[]
for i in range(N):
    q=full_poly(P,1+i); T={tuple(sorted(k)):v for k,v in q.items() if v}; a=-T[tuple(sorted((114+i,i,111)))]; exp={tuple(sorted((114+37*k+i,37*k+i,111+k))):-a for k in range(3)}; exp[(227+i,)]=1.; assert set(T)==set(exp) and all(abs(T[t]-exp[t])<1e-15 for t in exp) and P.cl[1+i]==P.cu[1+i]==-1 and (P.lb[227+i],P.ub[227+i])==(0,1); D.append(1/a)
assert all((P.lb[j],P.ub[j])==(.4,1) for j in range(111)); L0=[];H0=[]
for k in range(3): r=nz(39+k); assert r=={**{114+37*k+i:6. for i in range(N)},264+k:-168.} and P.cu[39+k]==0; a=nz(42+k); b=nz(45+k); assert a[111+k]==b[111+k]==1 and P.cl[42+k]==0 and P.cu[45+k]==0; L0.append(-a[264+k]); H0.append(-b[264+k])
for _ in range(50): v=rng.uniform(1,300,3); x=np.zeros(P.n); x[111:114]=v; assert abs(activity(P,0,x)+.98488578017961*np.sqrt(v).sum())<1e-9
f=2.45; assert nz(38)=={226:1.,264:-f,265:-f,266:-f} and nz(0)=={225:1.}; ub=objective(P,X); fn='runs/%s.kp'%nm
print(nm,'listed',ub,'viol',violation(P,X),'size ranges',list(zip(L0,H0)))
print('note: x_k<=ub requires V_k>=%s when used although variable bound says V_k>=lb always'%L0, [P.lb[111+k] for k in range(3)])
open(fn,'w').write('%d %.17g %.17g %.17g\n'%(N,.98488578017961,f,ub)+'\n'.join('%.17g %.17g'%t for t in zip(L0,H0))+'\n'+'\n'.join('%.17g %.17g %d %d %d'%(D[i],2*D[i],*[int(P.ub[114+37*k+i]) for k in range(3)]) for i in range(N)))
print(subprocess.run(['./kport',fn,'1','0','0']+['%.12g'%v for v in X[111:114]],capture_output=True,text=True).stdout.split('\n')[0])
o=subprocess.run(['./kport',fn,sys.argv[2],sys.argv[3],sys.argv[4]],capture_output=True,text=True); print(o.stdout.strip(),o.stderr.strip())
if 'PROVED' in o.stdout: b=float(o.stdout.split()[-1]); r=rec(nm,b,'numeric-cert','three reactor sizes branched, exact DP over products for batch counts in every size box (%s boxes)'%o.stdout.split()[2],x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
EOF
clang -O3 -mcpu=native -o kport kport.c && perl -e 'alarm 100; exec @ARGV' .venv/bin/python kport.py kport40 6 5e-5 400000 2>&1 | cut -c1-300
