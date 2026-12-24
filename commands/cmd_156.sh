# recorded: ex8_4_6
cd . && cat > fit3.c <<'EOF'
/* min sum (1-d_i/y_i)^2, y_i=sum_k a_k exp(-l_k t_i), |a_k|<=10, l in [0,.5]^3 (ordered).  Branch on l only.
   For any v:  obj >= sum_i min_{y in Y_i}(g_i(y)-v_i y) + sum_k min_{a,l}(a*phi_v(l)),  phi_v(l)=sum v_i exp(-l t_i), with a second-order Taylor enclosure of phi_v.
   v comes from the convex fit with tangent columns.  Y_i = values with (1-d/y)^2 <= threshold, where g_i is convex. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#define M 8
static double t[M],d[M],yl[M],yu[M],thr,AM=10,LM=.5; 
static double g(int i,double y){double r=1-d[i]/y;return r*r;} static double g1(int i,double y){return 2*(1-d[i]/y)*d[i]/(y*y);} static double g2(int i,double y){double q=d[i]/y;return 2*q/(y*y)*(3*q-2);}
static void ext(int i,double y,double*f,double*p,double*h){ double c=y<yl[i]?yl[i]:y>yu[i]?yu[i]:y,e=y-c; *h=g2(i,c); *p=g1(i,c)+*h*e; *f=g(i,c)+g1(i,c)*e+.5**h*e*e; }
static int chol(int n,double A[6][6],double*b){ for(int i=0;i<n;i++){ for(int j=0;j<=i;j++){ double s=A[i][j]; for(int k=0;k<j;k++)s-=A[i][k]*A[j][k]; if(i==j){ if(s<=0)return 0; A[i][i]=sqrt(s);} else A[i][j]=s/A[j][j]; } } for(int i=0;i<n;i++){double s=b[i];for(int k=0;k<i;k++)s-=A[i][k]*b[k];b[i]=s/A[i][i];} for(int i=n-1;i>=0;i--){double s=b[i];for(int k=i+1;k<n;k++)s-=A[k][i]*b[k];b[i]=s/A[i][i];} return 1; }
/* certified bound for multiplier v and coefficient ranges [al,au] */
static double cert(const double*v,const double*ys,const double*c,const double*r,const double*al,const double*au){ double L=0; for(int i=0;i<M;i++){ double y=ys[i]<yl[i]?yl[i]:ys[i]>yu[i]?yu[i]:ys[i]; L+=g(i,y)-v[i]*y; }
  for(int k=0;k<3;k++){ double p=0,s=0,q=0,T=0,ql=0,qu=0; for(int i=0;i<M;i++){ double e=exp(-c[k]*t[i]),el=exp(-(c[k]-r[k])*t[i]),eu=exp(-(c[k]+r[k])*t[i]),w=v[i]*t[i]*t[i]; p+=v[i]*e; s-=v[i]*t[i]*e; q+=w*e; T+=fabs(w)*t[i]*el; ql+=w>0?w*eu:w*el; qu+=w>0?w*el:w*eu; } if(q-r[k]*T>ql)ql=q-r[k]*T; if(q+r[k]*T<qu)qu=q+r[k]*T;
    double lo=1e300,hi=-1e300; for(int z=0;z<2;z++){ double e=z?r[k]:-r[k]; double a=p+s*e+.5*ql*e*e,b=p+s*e+.5*qu*e*e; if(a<lo)lo=a; if(b>hi)hi=b; } double pl=p,ph=p; if(ql>0&&fabs(s)<ql*r[k]) pl=p-.5*s*s/ql; else if(ql<=0) pl=lo; if(qu<0&&fabs(s)<-qu*r[k]) ph=p+.5*s*s/-qu; else if(qu>=0) ph=hi; if(pl<lo)lo=pl; if(ph>hi)hi=ph; if(p<lo)lo=p; if(p>hi)hi=p;
    double m=al[k]*lo,x; if((x=al[k]*hi)<m)m=x; if((x=au[k]*lo)<m)m=x; if((x=au[k]*hi)<m)m=x; L+=m; } return L; }
static double bound(const double*c,const double*r,double*al,double*au,double*sc,double*zz){
  double E[M][6]; for(int i=0;i<M;i++)for(int k=0;k<3;k++){ double e=exp(-c[k]*t[i]); E[i][k]=e; E[i][k+3]=-t[i]*e*r[k]; }
  for(int k=0;k<3;k++){al[k]=-AM;au[k]=AM;}
  /* coefficient ranges from the value windows: u.y=a_k+sum_j a_j(phi_u(l_j)-delta) */
  for(int pass=0;pass<2;pass++) for(int k=0;k<3;k++) for(int nc=3;nc<=6;nc+=3){ double A[6][6],b[6]={0}; for(int a=0;a<nc;a++)for(int e=0;e<=a;e++){double s=0;for(int i=0;i<M;i++)s+=E[i][a]*E[i][e]/(d[i]*d[i])*(1./(1));A[a][e]=s*(1+(a==e)*1e-13);} b[k]=1; if(nc==6)for(int a=3;a<6;a++){double f=1/sqrt(A[a][a]);for(int e=0;e<6;e++){if(e<=a)A[a][e]*=f;if(e>=a)A[e][a]*=f;}} if(!chol(nc,A,b))continue; double u[M],lo=0,hi=0; if(nc==6){for(int a=3;a<6;a++){double s=0;for(int i=0;i<M;i++)s+=E[i][a]*E[i][a]/(d[i]*d[i]);b[a]/=sqrt(s*(1+1e-13));}} for(int i=0;i<M;i++){u[i]=0;for(int a=0;a<nc;a++)u[i]+=E[i][a]*b[a];u[i]/=d[i]*d[i]; lo+=u[i]>0?u[i]*yl[i]:u[i]*yu[i]; hi+=u[i]>0?u[i]*yu[i]:u[i]*yl[i]; }
    double err=0; for(int j=0;j<3;j++){ double p=j==k?-1:0,s=0,T=0; for(int i=0;i<M;i++){double e=E[i][j];p+=u[i]*e;s-=u[i]*t[i]*e;T+=fabs(u[i])*t[i]*t[i]*exp(-(c[j]-r[j])*t[i]);} double m=fabs(al[j])>fabs(au[j])?fabs(al[j]):fabs(au[j]); err+=m*(fabs(p)+fabs(s)*r[j]+.5*T*r[j]*r[j]); } lo-=err*(1+1e-9)+1e-9; hi+=err*(1+1e-9)+1e-9; if(lo>al[k])al[k]=lo; if(hi<au[k])au[k]=hi; if(al[k]>au[k]) return 1e9; }
  double L[6],U[6],z[6]; for(int k=0;k<3;k++){ L[k]=al[k];U[k]=au[k]; double m=fabs(al[k])>fabs(au[k])?fabs(al[k]):fabs(au[k]); L[k+3]=-m;U[k+3]=m; } for(int a=0;a<6;a++){z[a]=zz[a]; if(z[a]<L[a])z[a]=L[a]; if(z[a]>U[a])z[a]=U[a];}
  double y[M],p[M],h[M],best=-1e300,F=0; int ok=0; for(int i=0;i<M;i++){double f;y[i]=0;for(int a=0;a<6;a++)y[i]+=E[i][a]*z[a];ext(i,y[i],&f,p+i,h+i);F+=f;}
  for(int it=0;it<40;it++){ double G[6]={0}; for(int a=0;a<6;a++)for(int i=0;i<M;i++)G[a]+=E[i][a]*p[i]; int fr[6],n=0; for(int a=0;a<6;a++){ if((z[a]<=L[a]&&G[a]>0)||(z[a]>=U[a]&&G[a]<0)) continue; fr[n++]=a; } double A[6][6],b[6],D[6],tr=0; if(!n)break; for(int a=0;a<n;a++){ double s=0; for(int i=0;i<M;i++)s+=E[i][fr[a]]*E[i][fr[a]]*h[i]; D[a]=1/sqrt(s+1e-300); }
    for(int a=0;a<n;a++){ b[a]=-G[fr[a]]*D[a]; for(int e=0;e<=a;e++){double s=0;for(int i=0;i<M;i++)s+=E[i][fr[a]]*E[i][fr[e]]*h[i];A[a][e]=s*D[a]*D[e]+(a==e)*1e-13;} } (void)tr; if(!chol(n,A,b)) break; double st=1; int done=0; for(int bt=0;bt<30;bt++,st*=.4){ double zn[6],yn[M],pn[M],hn[M],Fn=0; memcpy(zn,z,sizeof z); double pd=0; for(int a=0;a<n;a++){ int q=fr[a]; zn[q]=z[q]+st*b[a]*D[a]; if(zn[q]<L[q])zn[q]=L[q]; if(zn[q]>U[q])zn[q]=U[q]; pd+=G[q]*(zn[q]-z[q]); } for(int i=0;i<M;i++){double f;yn[i]=0;for(int a=0;a<6;a++)yn[i]+=E[i][a]*zn[a];ext(i,yn[i],&f,pn+i,hn+i);Fn+=f;} if(Fn<=F+1e-4*pd||fabs(pd)<1e-16){ done=(F-Fn<1e-11); memcpy(z,zn,sizeof z);memcpy(y,yn,sizeof y);memcpy(p,pn,sizeof p);memcpy(h,hn,sizeof h);F=Fn;ok=1;break;} } double Lb=cert(p,y,c,r,al,au); if(Lb>best)best=Lb; if(best>=thr||done||!ok)break; if(F<thr*.9&&it>8)break; }
  double Lb=cert(p,y,c,r,al,au); if(Lb>best)best=Lb; memcpy(zz,z,sizeof z);
  for(int k=0;k<3;k++){ double T=0; for(int i=0;i<M;i++)T+=fabs(p[i])*t[i]*t[i]*exp(-c[k]*t[i]); double m=fabs(al[k])>fabs(au[k])?fabs(al[k]):fabs(au[k]); sc[k]=m*T*r[k]*r[k]+1e-3*fabs(z[k+3])*0+1e-9*r[k]; }
  return best; }
typedef struct{double l[3],u[3],z[6];}box; static box*st; static long top,cap,cnt,cmax; static int busy,fail; static double wm=9; static pthread_mutex_t mx=PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv=PTHREAD_COND_INITIALIZER;
static void*work(void*_){ pthread_mutex_lock(&mx); for(;;){ while(!top&&busy&&!fail)pthread_cond_wait(&cv,&mx); if(fail||(!top&&!busy)){pthread_cond_broadcast(&cv);break;} box b=st[--top]; busy++; cnt++; if(cnt%2000000==0)fprintf(stderr,"boxes %ld stack %ld at %.5f %.5f %.5f width %.1e\n",cnt,top,b.l[0],b.l[1],b.l[2],b.u[0]-b.l[0]); pthread_mutex_unlock(&mx);
    int p=0,k=0; for(int a=0;a<2;a++) if(b.l[a]>b.u[a+1]) p=1; double c[3],r[3],al[3],au[3],sc[3]; if(!p){ for(int a=0;a<3;a++){c[a]=.5*(b.l[a]+b.u[a]);r[a]=.5*(b.u[a]-b.l[a])*(1+1e-12);} double L=bound(c,r,al,au,sc,b.z); p=L>=thr; for(int a=1;a<3;a++)if(sc[a]>sc[k])k=a; }
    pthread_mutex_lock(&mx); if(!p){ double w=b.u[k]-b.l[k]; if(w<wm)wm=w; if(w<1e-9||cnt>cmax){fail=1; fprintf(stderr,"stopped at %.8f %.8f %.8f width %.1e\n",b.l[0],b.l[1],b.l[2],w);} else{ if(top+2>cap){cap*=2;st=realloc(st,cap*sizeof(box));} double m=.5*(b.l[k]+b.u[k]); box q=b; q.u[k]=m; st[top++]=q; q=b; q.l[k]=m; st[top++]=q; } } busy--; pthread_cond_broadcast(&cv);} pthread_mutex_unlock(&mx); return 0; }
static double ur(unsigned*s){ return rand_r(s)/(double)RAND_MAX; }
int main(int ac,char**av){ FILE*f=fopen(av[1],"r"); int T=atoi(av[2]); thr=atof(av[3]); cmax=atol(av[4]); for(int i=0;i<M;i++)if(fscanf(f,"%lf %lf",t+i,d+i)!=2)return 1; double s=sqrt(thr)*(1+1e-9); for(int i=0;i<M;i++){yl[i]=d[i]/(1+s);yu[i]=d[i]/(1-s); if(yu[i]>1.4*d[i])return 2;}
  if(ac>5){ /* soundness: at random points near the listed solution inside random boxes the bound must not exceed the objective */ double x[6]; for(int k=0;k<6;k++)x[k]=atof(av[5+k]); unsigned sd=1; long bad=0,tot=0,inw=0; double tight=0,mg=1e9; for(int n=0;n<200000;n++){ double l[3],a[3],e=pow(10,-1-5*ur(&sd)); for(int k=0;k<3;k++){l[k]=x[3+k]*(1+e*(2*ur(&sd)-1)); a[k]=x[k]*(1+e*(2*ur(&sd)-1)*.3);} double o=0; int in=1; for(int i=0;i<M;i++){double y=0;for(int k=0;k<3;k++)y+=a[k]*exp(-l[k]*t[i]); o+=g(i,y); if(y<yl[i]||y>yu[i])in=0;} if(!in)continue; inw++; double c[3],r[3],al[3],au[3],sc[3],z[6]={a[0],a[1],a[2],0,0,0}; double w=pow(10,-1-6*ur(&sd)); for(int k=0;k<3;k++){ r[k]=w*(.2+ur(&sd)); c[k]=l[k]+r[k]*(2*ur(&sd)-1); if(c[k]-r[k]<0)c[k]=r[k]; } double L=bound(c,r,al,au,sc,z); tot++; if(L>o+1e-12)bad++; for(int k=0;k<3;k++)if(a[k]<al[k]-1e-12||a[k]>au[k]+1e-12)bad++; if(o-L<mg)mg=o-L; if(L>0)tight++; } printf("soundness: %ld tests, %ld violations, smallest slack %.2e, positive bounds %.0f\n",tot,bad,mg,tight); return 0; }
  cap=1<<16; st=malloc(cap*sizeof(box)); box b; memset(&b,0,sizeof b); for(int i=0;i<3;i++){b.l[i]=0;b.u[i]=LM;} st[top++]=b; pthread_t th[64]; for(int i=0;i<T;i++)pthread_create(th+i,0,work,0); for(int i=0;i<T;i++)pthread_join(th[i],0); printf("%s thr %.12g boxes %ld smallest width %.2e left %ld\n",fail?"FAILED":"PROVED",thr,cnt,wm,top); return 0; }
EOF
cat > fit3.py <<'EOF'
import sys,subprocess,re; from show import *; from ledger import rec; import numpy as np
P=read('ex8_4_6'); X=np.array(min([solx(P,z) for z in readsol('ex8_4_6').values()],key=lambda x:objective(P,x))); inc=objective(P,X)
ts=[]; ds=[]
for k in range(8):
    e=s(P.con[k]); m=re.findall(r'exp\(\(-([\d.e+-]+)\*x(\d+)\)\)\*x(\d+)',e); assert len(m)==3 and len({a for a,_,_ in m})==1 and sorted((int(b),int(c)) for _,b,c in m)==[(3,0),(4,1),(5,2)],e; ts.append(float(m[0][0])); assert {j:c for j,c in P.J[k].items() if c}=={6+k:-1.} and P.cl[k]==P.cu[k]==0
o=s(P.obj); 
for k in range(8): m=re.search(r'\(\(-([\d.e+-]+) \+ x%d\)/x%d\)\^2'%(6+k,6+k),o); ds.append(float(m.group(1)))
rng=np.random.default_rng(0)
for _ in range(20): x=rng.uniform(.1,1,P.n); assert abs(objective(P,x)-sum((1-d/x[6+k])**2 for k,d in enumerate(ds)))<1e-12*(1+objective(P,x))
print('t',ts,'d',ds,'inc',inc,'viol',violation(P,X),'x',X[:6]); open('runs/fit3.txt','w').write('\n'.join('%.17g %.17g'%a for a in zip(ts,ds)))
print(subprocess.run(['./fit3','runs/fit3.txt','1','%.17g'%(inc*1.5),'1',*['%.17g'%v for v in X[:6]]],capture_output=True,text=True).stdout.strip(),flush=True)
for rel in map(float,sys.argv[3].split(',')):
    r=subprocess.run(['./fit3','runs/fit3.txt',sys.argv[1],'%.17g'%(inc*(1-rel)),sys.argv[2]],capture_output=True,text=True); print('rel',rel,r.stdout.strip(),r.stderr.strip()[-160:],flush=True)
    if 'PROVED' not in r.stdout: break
    q=rec('ex8_4_6',float(inc*(1-rel)),'numeric-cert','branch and bound on the three decay rates; multiplier bound for the convex coefficient fit with second-order enclosures (%s boxes)'%r.stdout.split()[4],x=list(X)); print({k:q[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')},flush=True)
EOF
clang -O3 -mcpu=native -o fit3 fit3.c && perl -e 'alarm 100; exec @ARGV' .venv/bin/python fit3.py 5 3000000 0.5,0.1,0.01 2>&1 | cut -c1-330; tail -6 runs/truss2.log | cut -c1-220; tail -2 runs/hx3.log | cut -c1-220
