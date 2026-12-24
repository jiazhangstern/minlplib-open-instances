// certify f = g + phi_in(u,s) - phi_out(u',s') >= -delta over all states/actions (see memlp.py). file: constants, degrees, polynomials (power basis, normalized coords)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#define MX 24
typedef struct{double l,h;}I;
static double PUMP,L5,AM,BM,CF,TC,U0,U1,S0,S1,BETA,DEL;static int n,m;typedef struct{double c[MX][MX];}Pol;static Pol P[2],PX[2],PY[2];static int kind;static double TL,t0;static atomic_long nod;static atomic_int stopf;static double worst=1e300,wz[4];static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER;
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static I mk(double a,double b){I r={a,b};return r;}
static I add(I a,I b){return mk(a.l+b.l,a.h+b.h);}static I sub(I a,I b){return mk(a.l-b.h,a.h-b.l);}
static I mul(I a,I b){double p=a.l*b.l,q=a.l*b.h,r=a.h*b.l,s=a.h*b.h;return mk(fmin(fmin(p,q),fmin(r,s)),fmax(fmax(p,q),fmax(r,s)));}
static I sc(double k,I a){return k>=0?mk(k*a.l,k*a.h):mk(k*a.h,k*a.l);}
static double dpi(double c){return 1e-5*(12.09*2499*c*c+3.66*49*c-8e-2*124999*c*c*c+2.592e-4*6249999*c*c*c*c);}
static double dp1(double c){return 1e-5*(2*12.09*2499*c+3.66*49-3*8e-2*124999*c*c+4*2.592e-4*6249999*c*c*c);}
static double ev(const Pol*p,double x,double y){double r=0;for(int i=n;i>=0;i--){double t=0;for(int j=m;j>=0;j--)t=t*y+p->c[i][j];r=r*x+t;}return r;}
static I tay(const Pol*p,I X,I Y){double A[MX][MX],xc=.5*(X.l+X.h),yc=.5*(Y.l+Y.h),xr=.5*(X.h-X.l),yr=.5*(Y.h-Y.l);for(int i=0;i<=n;i++)for(int j=0;j<=m;j++)A[i][j]=p->c[i][j];
  for(int k=0;k<n;k++)for(int i=n-1;i>=k;i--)for(int j=0;j<=m;j++)A[i][j]+=xc*A[i+1][j];
  for(int k=0;k<m;k++)for(int j=m-1;j>=k;j--)for(int i=0;i<=n;i++)A[i][j]+=yc*A[i][j+1];
  double rad=0,px=1;for(int i=0;i<=n;i++){double py=1;for(int j=0;j<=m;j++){if(i+j)rad+=fabs(A[i][j])*px*py;py*=yr;}px*=xr;}rad=rad*(1+1e-12)+1e-9;return mk(A[0][0]-rad,A[0][0]+rad);}
static double nx(double u){return (2*u-U0-U1)/(U1-U0);}static double ny(double s){return (2*s-S0-S1)/(S1-S0);}
static double lt(double k){return k<1?log(49*k/(1-k)):1e9;}
static double Dd(double t,double k){return 1-t*(1-k);}
static double fval(const double*z,int*ok){double u=z[0],s=z[1],th=z[2],ka=z[3];*ok=0;double D=Dd(th,ka),T=fmin(lt(ka),TC);if(T<=0||th>=1||D<=0)return 1e300;double e=exp(-u),S=exp(s),a=AM*th,Ts=sqrt(a/BM),mod=a>0?(T<Ts?a/T+BM*T:2*sqrt(a*BM)):0,un=u-log(D),sn=s+log(1-th)-log(D);
  double v=PUMP+S*(L5*th*ka/D+e*(mod+CF*dpi(ka/(e*D))));if(kind)v+=ev(&P[0],nx(u),ny(s));if(kind==2)v-=BETA;else v-=ev(&P[1],nx(un),ny(sn));*ok=(kind==2||un<=U1)&&sn>=S0;return v;}
// lower bound; returns 1 if box can be discarded (infeasible or >= -DEL); sc_ = split scores
static int bnd(double*lo,double*hi,double*lb,double*sp){
  if(kind==2){ // final concentration fixed: th(1-ka)=1-exp(u-U1)=:r ; contract th and ka (outward rounded)
    for(int it=0;it<3;it++){double rl=1-exp(hi[0]-U1)-1e-12,rh=1-exp(lo[0]-U1)+1e-12;if(rl<0)rl=0;
      double a=rl/(1-lo[3])-1e-12,b=hi[3]<1?rh/(1-hi[3])+1e-12:1;if(a>lo[2])lo[2]=a;if(b<hi[2])hi[2]=b;if(lo[2]>hi[2]){*lb=0;return 1;}
      double c=hi[2]>0?1-rh/fmax(hi[2],1e-300)+0:0;(void)c;double kh=hi[2]>0?1-rl/hi[2]+1e-12:1,kl=lo[2]>0?1-rh/lo[2]-1e-12:0;if(kh<hi[3])hi[3]=kh;if(kl>lo[3])lo[3]=kl;if(lo[3]>hi[3]){*lb=0;return 1;}
      double q=(1-lo[3])*hi[2],p=(1-hi[3])*lo[2];if(q<1){double ul=U1+log(1-q)-1e-12;if(ul>lo[0])lo[0]=ul;}if(p>0&&p<1){double uh=U1+log(1-p)+1e-12;if(uh<hi[0])hi[0]=uh;}if(lo[0]>hi[0]){*lb=0;return 1;}}}
  I u=mk(lo[0],hi[0]),s=mk(lo[1],hi[1]),t=mk(lo[2],hi[2]),k=mk(lo[3],hi[3]);
  double Dl=fmax(Dd(t.h,k.l),1e-9),Dh=Dd(t.l,k.h);I un=mk(u.l-log(Dh),u.h-log(Dl));*lb=0;for(int i=0;i<4;i++)sp[i]=(hi[i]-lo[i]);sp[0]/=3;sp[1]/=1;
  if(un.l>U1+1e-11)return 1;if(kind==2&&un.h<U1-1e-11)return 1;if(t.l>=1)return 1;
  double snh=s.h+log(1-t.l)-log(Dd(t.l,k.l));if(snh<S0-1e-11)return 1;double snl=t.h<1?s.l+log(1-t.h)-log(Dd(t.h,k.h)):-1e3;
  I T=mk(fmax(fmin(lt(k.l),TC),0),fmin(lt(k.h),TC));if(T.h<=0)return 1;
  // D from the feasible part: u'<=U1 => D>=e^{u-U1}
  Dl=fmax(Dl,exp(u.l-U1)*(1-1e-12));I D=mk(Dl,Dh);un.h=fmin(un.h,u.h-log(Dl));
  I F=mk(t.l*k.l/Dd(t.l,k.l),t.h*k.h/fmax(Dd(t.h,k.h),1e-9));I S=mk(exp(s.l),exp(s.h)),e=mk(exp(-u.h),exp(-u.l));
  I cp=mk(k.l*exp(un.l),k.h*exp(un.h));I dp=mk(dpi(cp.l),dpi(cp.h));
  double al=AM*t.l,ah=AM*t.h;double Tsl=sqrt(al/BM),Tsh=sqrt(ah/BM);I mod;mod.l=al>0?(T.h<Tsl?al/T.h+BM*T.h:2*sqrt(al*BM)):0;mod.h=T.l>0?(T.l<Tsh?ah/T.l+BM*T.l:2*sqrt(ah*BM)):1e9;
  I G=add(sc(L5,F),mul(e,add(mod,sc(CF,dp))));I X=mk(nx(u.l),nx(u.h)),Y=mk(ny(s.l),ny(s.h));I in=mk(0,0);if(kind)in=tay(&P[0],X,Y);
  I Uc=mk(nx(fmax(un.l,U0)),nx(fmin(un.h,U1))),Yc=mk(ny(fmax(snl,S0)),ny(fmin(snh,S1)));I out=kind==2?mk(BETA,BETA):tay(&P[1],Uc,Yc);
  *lb=PUMP+S.l*G.l+in.l-out.h;if(*lb>=-DEL)return 1;
  if(t.h>=.999||T.l<=0||hi[0]-lo[0]>.4||hi[2]-lo[2]>.2||hi[3]-lo[3]>.2)return 0;
  Dl=Dd(t.h,k.l);D=mk(Dl,Dh);I iD=mk(1/Dh,1/Dl),iD2=mul(iD,iD);un=mk(u.l-log(Dh),u.h-log(Dl));cp=mk(k.l*exp(un.l),k.h*exp(un.h));dp=mk(dpi(cp.l),dpi(cp.h));I d1=mk(dp1(cp.l),dp1(cp.h));
  I w=mk(1-k.h,1-k.l),o=mk(1-t.h,1-t.l),eu=mk(exp(u.l),exp(u.h));
  I mt=mk(AM/fmin(T.h,Tsh),AM/fmin(T.l,fmax(Tsl,1e-9))),mT=mk(fmin(0,BM-ah/(T.l*T.l)),fmin(0,BM-al/(T.h*T.h)));
  double gk=1/(k.l*(1-k.l)),gk2=1/(k.h*(1-k.h)),gm=k.l<=.5&&k.h>=.5?4:fmin(gk,gk2);I Tk=mk(lt(k.h)>TC?0:gm,lt(k.l)>=TC?0:fmax(gk,gk2));
  I U_=mk(nx(un.l),nx(un.h)),Y_=mk(ny(snl),ny(snh));double cx=2/(U1-U0),cy=2/(S1-S0);I iu=mk(0,0),is=iu,ou=iu,os=iu;if(kind){iu=sc(cx,tay(&PX[0],X,Y));is=sc(cy,tay(&PY[0],X,Y));}if(kind<2){ou=sc(cx,tay(&PX[1],U_,Y_));os=sc(cy,tay(&PY[1],U_,Y_));}
  I unt=mul(w,iD),unk=sc(-1,mul(t,iD));   // d un/d th, d un/d ka
  G=add(sc(L5,mk(t.l*k.l/Dd(t.l,k.l),t.h*k.h/Dd(t.h,k.h))),mul(e,add(mod,sc(CF,dp))));
  I g[4];g[0]=sub(add(mul(mul(S,e),sub(sc(CF,mul(d1,cp)),add(mod,sc(CF,dp)))),iu),ou);g[1]=sub(add(mul(S,G),is),os);
  g[2]=add(sub(mul(S,add(sc(L5,mul(k,iD2)),mul(e,add(mt,sc(CF,mul(mul(d1,cp),mul(w,iD))))))),mul(ou,unt)),mul(os,mul(k,mul(iD,mk(1/o.h,1/o.l)))));
  g[3]=add(mul(S,add(sc(L5,mul(mul(t,o),iD2)),mul(e,add(mul(mT,Tk),sc(CF,mul(mul(d1,eu),mul(o,iD2))))))),mul(add(ou,os),mul(t,iD)));
  double z[4];int ok;for(int i=0;i<4;i++)z[i]=.5*(lo[i]+hi[i]);double v=fval(z,&ok);
  if(kind==2){double c2=.5*(g[2].l+g[2].h),cu=.5*(unt.l+unt.h),la=-c2/cu;double unc=z[0]-log(Dd(z[2],z[3]));v+=la*(unc-U1);g[0]=add(g[0],mk(la,la));g[2]=add(g[2],sc(la,unt));g[3]=add(g[3],sc(la,unk));}
  double b=v;for(int i=0;i<4;i++){double q=fmax(fabs(g[i].l),fabs(g[i].h))*.5*(hi[i]-lo[i]);b-=q;sp[i]=q;}if(b>*lb)*lb=b;return *lb>=-DEL;}
typedef struct{double l[4],h[4];}B;static B*Q;static int nQ;static atomic_int nx_;static double MINW=1e-7;
static void*work(void*a){B*st=malloc(sizeof(B)*20000);for(;;){int i=atomic_fetch_add(&nx_,1);if(i>=nQ||stopf)break;int top=0;st[top++]=Q[i];
    while(top){B b=st[--top];long c=atomic_fetch_add(&nod,1);if((c&65535)==0&&now()-t0>TL){atomic_store(&stopf,1);break;}double lb,sp[4];if(bnd(b.l,b.h,&lb,sp))continue;
      double z[4];int ok;for(int q=0;q<4;q++)z[q]=.5*(b.l[q]+b.h[q]);if(kind!=2){double v=fval(z,&ok);if(ok&&v<-DEL){pthread_mutex_lock(&mu);if(v<worst){worst=v;memcpy(wz,z,sizeof wz);}pthread_mutex_unlock(&mu);atomic_store(&stopf,2);break;}}
      int d=0;for(int q=1;q<4;q++)if(sp[q]>sp[d])d=q;if(b.h[d]-b.l[d]<MINW){int e=0;for(int q=1;q<4;q++)if(b.h[q]-b.l[q]>b.h[e]-b.l[e])e=q;d=e;if(b.h[d]-b.l[d]<MINW){pthread_mutex_lock(&mu);worst=lb;memcpy(wz,z,sizeof wz);pthread_mutex_unlock(&mu);atomic_store(&stopf,3);break;}}
      B c1=b;double md=.5*(b.l[d]+b.h[d]);c1.h[d]=md;b.l[d]=md;if(top>19990){atomic_store(&stopf,4);break;}st[top++]=c1;st[top++]=b;}}
  free(st);return 0;}
static void rd(FILE*f,Pol*p){memset(p,0,sizeof *p);for(int i=0;i<=n;i++)for(int j=0;j<=m;j++)if(fscanf(f,"%lf",&p->c[i][j])!=1)exit(1);}
static void der(const Pol*p,Pol*x,Pol*y){memset(x,0,sizeof *x);memset(y,0,sizeof *y);for(int i=0;i<=n;i++)for(int j=0;j<=m;j++){if(i<n)x->c[i][j]=(i+1)*p->c[i+1][j];if(j<m)y->c[i][j]=(j+1)*p->c[i][j+1];}}
int main(int c,char**v){FILE*f=fopen(v[1],"r");DEL=atof(v[2]);int nt=atoi(v[3]);TL=atof(v[4]);int ns;if(fscanf(f,"%lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %d %d %d",&PUMP,&L5,&AM,&BM,&CF,&TC,&U0,&U1,&S0,&S1,&BETA,&n,&m,&ns)!=14)return 1;Pol*R=calloc(ns,sizeof(Pol));for(int i=0;i<ns-1;i++)rd(f,&R[i]);
  if(c>5){ // random gradient test of the enclosure
    kind=1;P[0]=R[0];P[1]=R[1];for(int q=0;q<2;q++)der(&P[q],&PX[q],&PY[q]);srand48(1);long bad=0,cnt=0;double mg=1e300;for(int r=0;r<300000;r++){double l[4],h[4],lb,sp[4];double w=pow(10,-3*drand48());l[0]=U0+(U1-U0)*drand48();l[1]=S0+(S1-S0)*drand48();l[2]=.98*drand48();l[3]=.021+.95*drand48()*drand48();h[0]=fmin(l[0]+w*drand48(),U1);h[1]=fmin(l[1]+w*.3*drand48(),S1);h[2]=fmin(l[2]+w*.3*drand48(),.99);h[3]=fmin(l[3]+w*.3*drand48(),.99);double D0=DEL;DEL=-1e300;int z=bnd(l,h,&lb,sp);DEL=D0;if(z)continue;
      for(int q=0;q<20;q++){double x[4];int ok;for(int i=0;i<4;i++)x[i]=l[i]+(h[i]-l[i])*drand48();double y=fval(x,&ok);if(!ok)continue;cnt++;if(y<lb-1e-6)bad++;if(y-lb<mg)mg=y-lb;}}printf("enclosure test: %ld points, %ld below the bound, smallest slack %.3g\n",cnt,bad,mg);return 0;}
  int all=1;for(int s=0;s<ns;s++){kind=s==0?0:s==ns-1?2:1;if(s){P[0]=R[s-1];der(&P[0],&PX[0],&PY[0]);}if(s<ns-1){P[1]=R[s];der(&P[1],&PX[1],&PY[1]);}
    Q=malloc(sizeof(B)*20000);nQ=0;int a0=s?12:1,a1=s?6:1;for(int i=0;i<a0;i++)for(int j=0;j<a1;j++)for(int k=0;k<10;k++)for(int l=0;l<10;l++){B b;b.l[0]=s?U0+(U1-U0)*i/a0:U0;b.h[0]=s?U0+(U1-U0)*(i+1)/a0:U0;b.l[1]=s?S0+(S1-S0)*j/a1:S1;b.h[1]=s?S0+(S1-S0)*(j+1)/a1:S1;b.l[2]=k*.1;b.h[2]=k==9?1:(k+1)*.1;b.l[3]=.02+.98*pow(l/10.,2);b.h[3]=l==9?1:.02+.98*pow((l+1)/10.,2);Q[nQ++]=b;}
    for(int i=nQ-1;i>0;i--){int j=(int)(drand48()*(i+1));B t=Q[i];Q[i]=Q[j];Q[j]=t;}
    atomic_store(&nx_,0);atomic_store(&nod,0);atomic_store(&stopf,0);worst=1e300;t0=now();pthread_t th[32];for(int i=0;i<nt;i++)pthread_create(th+i,0,work,0);for(int i=0;i<nt;i++)pthread_join(th[i],0);int sf=atomic_load(&stopf);all&=!sf;
    printf("stage %d: %s boxes %ld %.0fs",s+1,sf==0?"PROVED":sf==1?"TIME":sf==2?"VIOLATED":"STUCK",(long)nod,now()-t0);if(sf>1)printf(" value %.4f at u %.5f s %.5f th %.5f ka %.5f",worst,wz[0],wz[1],wz[2],wz[3]);printf("\n");fflush(stdout);free(Q);}
  printf("%s\n",all?"CERTIFIED":"NOT CERTIFIED");return all?0:2;}
