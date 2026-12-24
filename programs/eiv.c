/* min over theta in R^d of sum_i min_{t in I_i} H_i(t, v), v = theta . p(t).   Interval second-order bound per theta box (centre c, half widths h):
   H_i(t,c.p(t)+w) >= H_i(t,v0(t)) + H_v w + m/2 w^2, w=p(t).delta; the linear part around a reference (t*,g*) is summed over i BEFORE minimising over delta.
   mode 2: errors-in-variables cubic, H=(t-x)^2+(v-y)^2, p = Lagrange basis on 4 nodes. mode 7: reactor fit, H(T,v)=min_a of five squares with u=e^v, p linear in 800/T-1. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
typedef struct{double l,h;} iv; typedef struct{iv f,a,b,aa,ab,bb;} J; /* jet in (t,v) */
#define E 4e-16
static inline iv I(double l,double h){iv r={l,h};return r;} static inline iv pt(double x){return I(x,x);}
static inline iv ou(double l,double h){iv r={l-E*fabs(l)-1e-300,h+E*fabs(h)+1e-300};return r;}
static inline iv ad(iv a,iv b){return ou(a.l+b.l,a.h+b.h);} static inline iv ng(iv a){return I(-a.h,-a.l);} static inline iv sb(iv a,iv b){return ou(a.l-b.h,a.h-b.l);}
static inline iv ml(iv a,iv b){double p=a.l*b.l,q=a.l*b.h,r=a.h*b.l,s=a.h*b.h; return ou(fmin(fmin(p,q),fmin(r,s)),fmax(fmax(p,q),fmax(r,s)));}
static inline iv sq(iv a){double p=a.l*a.l,q=a.h*a.h; return ou(a.l<=0&&a.h>=0?0:fmin(p,q),fmax(p,q));} static inline iv sc(iv a,double c){return c>=0?ou(a.l*c,a.h*c):ou(a.h*c,a.l*c);}
static inline double mg(iv a){return fmax(fabs(a.l),fabs(a.h));} static inline iv inv(iv a){return ou(1/a.h,1/a.l);} static inline iv ex(iv a){double l=exp(a.l),h=exp(a.h);return I(l*(1-1e-15),h*(1+1e-15));}
static J jad(J x,J y){J r={ad(x.f,y.f),ad(x.a,y.a),ad(x.b,y.b),ad(x.aa,y.aa),ad(x.ab,y.ab),ad(x.bb,y.bb)};return r;} static J jsc(J x,double c){J r={sc(x.f,c),sc(x.a,c),sc(x.b,c),sc(x.aa,c),sc(x.ab,c),sc(x.bb,c)};return r;}
static J jco(J x,double c){x.f=ad(x.f,pt(c));return x;}
static J jml(J x,J y){J r; r.f=ml(x.f,y.f); r.a=ad(ml(x.a,y.f),ml(x.f,y.a)); r.b=ad(ml(x.b,y.f),ml(x.f,y.b)); r.aa=ad(ad(ml(x.aa,y.f),ml(x.f,y.aa)),sc(ml(x.a,y.a),2)); r.bb=ad(ad(ml(x.bb,y.f),ml(x.f,y.bb)),sc(ml(x.b,y.b),2)); r.ab=ad(ad(ml(x.ab,y.f),ml(x.f,y.ab)),ad(ml(x.a,y.b),ml(x.b,y.a))); return r;}
static J jch(J x,iv f,iv d,iv dd){J r; r.f=f; r.a=ml(d,x.a); r.b=ml(d,x.b); r.aa=ad(ml(dd,sq(x.a)),ml(d,x.aa)); r.bb=ad(ml(dd,sq(x.b)),ml(d,x.bb)); r.ab=ad(ml(dd,ml(x.a,x.b)),ml(d,x.ab)); return r;}
static J jsq(J x){return jch(x,sq(x.f),sc(x.f,2),pt(2));} static J jinv(J x){iv q=inv(x.f),q2=sq(q);return jch(x,q,ng(q2),sc(ml(q2,q),2));} static J jex(J x){iv q=ex(x.f);return jch(x,q,q,q);}
static int mode,d,N; static double dat[64][5],Tl[64],Th[64],nod[4],UB,thr,eps,lo0[4],hi0[4];
static J H(int i,iv t,iv v){ iv z=pt(0),o=pt(1); J T={t,o,z,z,z,z},V={v,z,o,z,z,z}; if(mode==2) return jad(jsq(jco(T,-dat[i][0])),jsq(jco(V,-dat[i][1])));
  const double*c=dat[i]; J u=jex(V),T3=jco(T,-c[3]); J n=jco(jml(u,jco(jsc(T3,10),c[0]+c[2])),c[0]+c[1]); J D=jco(jad(jsc(u,2),jsc(jsq(u),102)),2); J r=jad(jsq(T3),jsq(jco(T,-c[4]))); return jad(jco(r,c[0]*c[0]+c[1]*c[1]+c[2]*c[2]),jsc(jml(jsq(n),jinv(D)),-1)); }
static void P(iv t,iv*p,iv*q,iv*r){ /* basis value, first, second derivative on t */
  if(mode==2){ for(int j=0;j<4;j++){ double den=1; int k[3],c=0; for(int m=0;m<4;m++) if(m!=j){den*=nod[j]-nod[m];k[c++]=m;} iv a=sb(t,pt(nod[k[0]])),b=sb(t,pt(nod[k[1]])),e=sb(t,pt(nod[k[2]])); p[j]=sc(ml(ml(a,b),e),1/den); q[j]=sc(ad(ad(ml(a,b),ml(a,e)),ml(b,e)),1/den); r[j]=sc(ad(ad(a,b),e),2/den); } }
  else { iv s=ad(sc(inv(t),800),pt(-1)),s1=sc(sq(inv(t)),-800),s2=sc(ml(sq(inv(t)),inv(t)),1600); double w=1/(nod[0]-nod[1]); p[0]=sc(sb(s,pt(nod[1])),w);q[0]=sc(s1,w);r[0]=sc(s2,w); p[1]=sc(sb(pt(nod[0]),s),w);q[1]=sc(s1,-w);r[1]=sc(s2,-w); } }
typedef struct{double a,b,lb,cu;} cell;
static cell mk(int i,double a,double b,const double*c,const double*h,double ts,double gs,const double*ps,double*nat){
  cell z; z.a=a;z.b=b; double m=.5*(a+b),w=.5*(b-a)*(1+1e-12); iv t=I(a,b),p[4],q[4],r[4],pm[4],qm[4],rm[4]; P(t,p,q,r); P(pt(m),pm,qm,rm); iv v0=pt(0),v1=pt(0),v2=pt(0),vm=pt(0),v1m=pt(0); double W=0,Cc=0,Ccm=0; for(int j=0;j<d;j++){ iv pj=ad(pm[j],sc(q[j],1)); double e=mg(q[j])*w; pj=I(fmax(p[j].l,pm[j].l-e),fmin(p[j].h,pm[j].h+e)); v1=ad(v1,sc(q[j],c[j]));v2=ad(v2,sc(r[j],c[j]));vm=ad(vm,sc(pm[j],c[j]));v1m=ad(v1m,sc(qm[j],c[j])); W+=mg(pj)*h[j]; Cc+=fmax(fabs(pj.l-ps[j]),fabs(pj.h-ps[j]))*h[j]; Ccm+=fabs(pm[j].l-ps[j])*h[j]; }
  v1=I(fmax(v1.l,v1m.l-mg(v2)*w),fmin(v1.h,v1m.h+mg(v2)*w)); double e=mg(v1)*w; v0=I(vm.l-e,vm.h+e); W*=1+1e-12;
  J A=H(i,pt(m),vm),B=H(i,t,v0),C=H(i,t,I(v0.l-W,v0.h+W));
  iv D=ad(A.a,ml(A.b,v1m)); iv D2=ad(ad(B.aa,sc(ml(B.ab,v1),2)),ad(ml(B.bb,sq(v1)),ml(B.b,v2))); double g=mg(D),k=D2.l,low; if(k>0&&g<k*w) low=-g*g/(2*k); else low=-g*w+.5*k*w*w; low=A.f.l+low; if(B.f.l>low) low=B.f.l;
  iv Hv=B.b; double sl=mg(ad(B.ab,ml(B.bb,v1)))*w; Hv=I(fmax(Hv.l,A.b.l-sl),fmin(Hv.h,A.b.h+sl)); double dl=fmax(fabs(Hv.l-gs),fabs(Hv.h-gs)),mm=C.bb.l,pen; if(mm>0&&dl<mm*W) pen=-dl*dl/(2*mm); else pen=-dl*W+.5*mm*W*W; z.lb=low+pen-fabs(gs)*Cc; z.lb-=1e-14*(fabs(low)+fabs(pen)+1);
  double dm=fabs(A.b.l-gs),pm_; if(mm>0&&dm<mm*W) pm_=-dm*dm/(2*mm); else pm_=-dm*W+.5*mm*W*W; z.cu=A.f.h+pm_-fabs(gs)*Ccm; *nat=C.f.l; if(mode==7){ /* first-order form in w for wide boxes */ double q1=low-mg(C.b)*W; if(q1>*nat) *nat=q1; } return z; }
static double lower(const double*c,const double*h){ double S=0,G[4]={0},N1=0; for(int i=0;i<N;i++){ /* reference minimiser */
    double bt=Tl[i],bv=1e300; iv p[4],q[4],r[4]; for(int k=0;k<=24;k++){ double t=Tl[i]+(Th[i]-Tl[i])*k/24; P(pt(t),p,q,r); double v=0; for(int j=0;j<d;j++)v+=c[j]*p[j].l; double f=H(i,pt(t),pt(v)).f.l; if(f<bv){bv=f;bt=t;} }
    for(int k=0;k<6;k++){ P(pt(bt),p,q,r); double v=0,v1=0,v2=0; for(int j=0;j<d;j++){v+=c[j]*p[j].l;v1+=c[j]*q[j].l;v2+=c[j]*r[j].l;} J A=H(i,pt(bt),pt(v)); double g=A.a.l+A.b.l*v1,k2=A.aa.l+2*A.ab.l*v1+A.bb.l*v1*v1+A.b.l*v2; if(k2<=0) break; double nt=fmin(fmax(bt-g/k2,Tl[i]),Th[i]); if(fabs(nt-bt)<1e-13) break; bt=nt; }
    P(pt(bt),p,q,r); double ps[4],v=0; for(int j=0;j<d;j++){ps[j]=p[j].l;v+=c[j]*ps[j];} double gs=H(i,pt(bt),pt(v)).b.l; for(int j=0;j<d;j++) G[j]+=gs*ps[j];
    cell L[400]; double nt[400]; int n=0; double cu=1e300; for(int k=0;k<8;k++){ double a=k?L[k-1].b:Tl[i],b=k==7?Th[i]:Tl[i]+(Th[i]-Tl[i])*(k+1)/8; L[n]=mk(i,a,b,c,h,bt,gs,ps,nt+n); if(L[n].cu<cu)cu=L[n].cu; n++; }
    double mn,m1; for(;;){ int k=0; for(int a=1;a<n;a++) if(L[a].lb<L[k].lb) k=a; mn=L[k].lb; if(n>=390||mn>=cu-eps/(40.*N)*10||L[k].b-L[k].a<1e-6*(Th[i]-Tl[i])) break; double m=.5*(L[k].a+L[k].b),b=L[k].b; L[k]=mk(i,L[k].a,m,c,h,bt,gs,ps,nt+k); L[n]=mk(i,m,b,c,h,bt,gs,ps,nt+n); if(L[k].cu<cu)cu=L[k].cu; if(L[n].cu<cu)cu=L[n].cu; n++; }
    m1=1e300; for(int a=0;a<n;a++) if(nt[a]<m1) m1=nt[a]; S+=mn; N1+=m1; }
  for(int j=0;j<d;j++) S-=fabs(G[j])*h[j]; S-=1e-12*fabs(S); N1-=1e-12*fabs(N1); return fmax(S,N1); }
typedef struct{double c[4],h[4];int dep;} box; static box*st; static long top,cap; static int busy; static long cnt,cntmax; static pthread_mutex_t mx=PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv=PTHREAD_COND_INITIALIZER; static int fail; static double hmin=1e9;
static void*work(void*_){ pthread_mutex_lock(&mx); for(;;){ while(!top&&busy&&!fail) pthread_cond_wait(&cv,&mx); if(fail||(!top&&!busy)){pthread_cond_broadcast(&cv);break;} box b=st[--top]; busy++; long id=++cnt; pthread_mutex_unlock(&mx); double lb=lower(b.c,b.h); int pr=lb>=thr; double hm=0; int k=0; for(int j=0;j<d;j++) if(b.h[j]>hm){hm=b.h[j];k=j;}
    pthread_mutex_lock(&mx); if(id%20000==0){ fprintf(stderr,"boxes %ld stack %ld depth %d h %.2e lb %.6f\n",cnt,top,b.dep,hm,lb); } if(!pr){ if(hm<hmin)hmin=hm; if(hm<1e-9||cnt>cntmax){fail=1;} else { box q=b; q.h[k]*=.5; q.dep++; q.h[k]*=1+1e-15; if(top+2>cap){cap*=2;st=realloc(st,cap*sizeof(box));} q.c[k]=b.c[k]-.5*b.h[k]; st[top++]=q; q.c[k]=b.c[k]+.5*b.h[k]; st[top++]=q; } } busy--; pthread_cond_broadcast(&cv); } pthread_mutex_unlock(&mx); return 0; }
int main(int ac,char**av){ FILE*f=fopen(av[1],"r"); int T=atoi(av[2]); cntmax=atol(av[3]); double rel=atof(av[4]); if(fscanf(f,"%d%d%d%lf",&mode,&d,&N,&UB)!=4) return 1; for(int j=0;j<d;j++) if(fscanf(f,"%lf%lf%lf",nod+j,lo0+j,hi0+j)!=3) return 1; for(int i=0;i<N;i++){ if(fscanf(f,"%lf%lf",Tl+i,Th+i)!=2) return 1; for(int k=0;k<(mode==2?2:5);k++) if(fscanf(f,"%lf",&dat[i][k])!=1) return 1; }
  eps=rel*UB; thr=UB-eps; if(ac>5){ /* test: random boxes, compare bound with sampled values */ double M=atof(av[5]); srand48(7); long bad=0,ng_=0; double worst=1e300; double c0[4]; for(int j=0;j<d;j++) c0[j]=atof(av[6+j]); for(int r=0;r<400;r++){ double c[4],h[4],s=pow(10,-4*drand48())*M; for(int j=0;j<d;j++){c[j]=c0[j]+(drand48()-.5)*4*s;h[j]=s*drand48();} double lb=lower(c,h); for(int q=0;q<12;q++){ double th[4],F=0; for(int j=0;j<d;j++) th[j]=c[j]+h[j]*(q<8?((q>>(j%3)&1)?1:-1):2*drand48()-1); for(int i=0;i<N;i++){ double m=1e300; for(int k=0;k<=160;k++){ double t=Tl[i]+(Th[i]-Tl[i])*k/160; iv p[4],q1[4],r1[4]; P(pt(t),p,q1,r1); double v=0; for(int j=0;j<d;j++)v+=th[j]*p[j].l; double y=H(i,pt(t),pt(v)).f.h; if(y<m)m=y; } F+=m; } ng_++; if(F<lb-1e-9*fabs(lb)) bad++; if(F-lb<worst) worst=F-lb; } } printf("soundness: %ld violations of %ld, smallest margin %.3e\n",bad,ng_,worst); double hz[4]={0}; printf("value at centre %.10f listed %.10f\n",lower(c0,hz),UB); return bad!=0; }
  cap=1<<16; st=malloc(cap*sizeof(box)); box b; for(int j=0;j<4;j++){b.c[j]=j<d?.5*(lo0[j]+hi0[j]):0;b.h[j]=j<d?.5*(hi0[j]-lo0[j])*(1+1e-12):0;} b.dep=0; st[top++]=b; pthread_t t[64]; for(int i=0;i<T;i++)pthread_create(t+i,0,work,0); for(int i=0;i<T;i++)pthread_join(t[i],0); printf("%s boxes %ld smallest half width split %.2e bound %.12f\n",fail?"FAILED":"PROVED",cnt,hmin,thr); return fail; }
