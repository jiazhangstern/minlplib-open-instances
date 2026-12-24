/* feedtray: 3-D branch and bound per feed tray. usage: feed_bb f target seconds ; proves no feasible (D,e,r) has 50 r - D < target */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include "feed_tab.h"
#define D3 3
#define mn(x,y) ((x)<(y)?(x):(y))
#define mx(x,y) ((x)>(y)?(x):(y))
#define E 1e-12
typedef struct {double l,h,c,a[D3],b[D3];} I;
static double dx[D3];
static void im(double a,double b,double c,double d,double*l,double*h){double p=a*c,q=a*d,r=b*c,s=b*d;*l=mn(mn(p,q),mn(r,s));*h=mx(mx(p,q),mx(r,s));}
static void tight(I*r){double p=0;for(int i=0;i<D3;i++)p+=mx(fabs(r->a[i]),fabs(r->b[i]))*dx[i];double pad=E*(1+fabs(r->c)+p);r->l-=pad;r->h+=pad;r->l=mx(r->l,r->c-p-pad);r->h=mn(r->h,r->c+p+pad);}
static I cst(double x){I r;memset(&r,0,sizeof r);r.l=r.h=r.c=x;return r;}
static I lin(const I*x,double k,const I*y,double m,double c0){I r;r.c=k*x->c+m*y->c+c0;double a,b,c,d;im(x->l,x->h,k,k,&a,&b);im(y->l,y->h,m,m,&c,&d);r.l=a+c+c0;r.h=b+d+c0;for(int i=0;i<D3;i++){im(x->a[i],x->b[i],k,k,&a,&b);im(y->a[i],y->b[i],m,m,&c,&d);r.a[i]=a+c;r.b[i]=b+d;}tight(&r);return r;}
static I mul(const I*x,const I*y){I r;r.c=x->c*y->c;im(x->l,x->h,y->l,y->h,&r.l,&r.h);for(int i=0;i<D3;i++){double a,b,c,d;im(x->a[i],x->b[i],y->l,y->h,&a,&b);im(y->a[i],y->b[i],x->l,x->h,&c,&d);r.a[i]=a+c;r.b[i]=b+d;}tight(&r);return r;}
static I inv(const I*y){I r;r.c=1/y->c;r.l=1/y->h;r.h=1/y->l;double u=-mx(r.l*r.l,r.h*r.h),v=-mn(r.l*r.l,r.h*r.h);for(int i=0;i<D3;i++)im(y->a[i],y->b[i],u,v,&r.a[i],&r.b[i]);tight(&r);return r;}   /* y>0 only */
static double cheb(const double*c,double y){double t=2*(y-YA)/(YB-YA)-1,b1=0,b2=0;for(int i=DEG;i>0;i--){double q=2*t*b1-b2+c[i];b2=b1;b1=q;}return t*b1-b2+c[0];}
/* range of f and f' of table k over [l,h] */
static void frange(int k,double l,double h,double*fl,double*fh,double*dl,double*dh){double c=.5*(l+h),w=.5*(h-l);int i0=(int)floor((l-YA)/(YB-YA)*NC-1e-9),i1=(int)floor((h-YA)/(YB-YA)*NC+1e-9);i0=mx(0,mn(NC-1,i0));i1=mx(0,mn(NC-1,i1));double M=0;for(int i=i0;i<=i1;i++)M=mx(M,M2_[k][i]);double d=cheb(T1_[k],c),f=cheb(T0_[k],c);*dl=d-M*w-1e-9;*dh=d+M*w+1e-9;double s=fabs(d)*w+.5*M*w*w+FERR;*fl=f-s;*fh=f+s;}
static I fun(int k,const I*y){I r;double dl,dh;r.c=cheb(T0_[k],y->c);frange(k,y->l,y->h,&r.l,&r.h,&dl,&dh);for(int i=0;i<D3;i++)im(y->a[i],y->b[i],dl,dh,&r.a[i],&r.b[i]);tight(&r);return r;}
static int clip(I*y,double lo,double hi){if(y->h<lo||y->l>hi)return 0;y->l=mx(y->l,lo);y->h=mn(y->h,hi);return 1;}
/* solve (e-x)hV(y)-(e-y)hL-Q(y-x)=0 for y */
static int step(int k,const I*x,const I*h,const I*e,const I*Q,I*y){
 /* no root in [0,1] at all: G has one fixed sign on [0,1] (G is monotone there) */
 {I ex=lin(e,1,x,-1,0);double fl,fh,dl,dh,a,b,g0l,g0h,g1l,g1h,p,q;frange(k,0,1,&fl,&fh,&dl,&dh);im(ex.l,ex.h,dl,dh,&a,&b);double gl=a+h->l-Q->h,gh=b+h->h-Q->l;if(gl>0||gh<0){
  double v=cheb(T0_[k],0);im(ex.l,ex.h,v-FERR,v+FERR,&a,&b);im(e->l,e->h,h->l,h->h,&p,&q);g0l=a-q;g0h=b-p;im(Q->l,Q->h,x->l,x->h,&p,&q);g0l+=p;g0h+=q;
  v=cheb(T0_[k],1);im(ex.l,ex.h,v-FERR,v+FERR,&a,&b);im(e->l-1,e->h-1,h->l,h->h,&p,&q);g1l=a-q;g1h=b-p;im(Q->l,Q->h,1-x->h,1-x->l,&p,&q);g1l-=q;g1h-=p;
  if((g0l>1e-11&&g1l>1e-11)||(g0h<-1e-11&&g1h<-1e-11))return 0;}}
 double yc=.5*(x->c+e->c);for(int it=0;it<40;it++){double g=(e->c-x->c)*cheb(T0_[k],yc)-(e->c-yc)*h->c-Q->c*(yc-x->c),d=(e->c-x->c)*cheb(T1_[k],yc)+h->c-Q->c,s=g/d;yc-=s;if(!(yc>-1&&yc<2))return 2;yc=mx(YA,mn(YB,yc));if(fabs(s)<1e-15)break;}
 if(yc<YA+1e-3||yc>YB-1e-3)return 2;
 I ex=lin(e,1,x,-1,0);double fl,fh,dl,dh,a,b;
 /* sign of dG/dy over the whole admissible range [0,1] and the centre: one root only */
 frange(k,mn(0,yc),mx(1,yc),&fl,&fh,&dl,&dh);im(ex.l,ex.h,dl,dh,&a,&b);double gl=a+h->l-Q->h,gh=b+h->h-Q->l;if(gl<=0&&gh>=0)return 2;
 double rad=1e-9;for(int it=0;it<60;it++){double yl=yc-rad,yh=yc+rad;if(yl<YA||yh>YB)return 2;frange(k,yl,yh,&fl,&fh,&dl,&dh);im(ex.l,ex.h,dl,dh,&a,&b);double Gl=a+h->l-Q->h,Gh=b+h->h-Q->l;if(Gl<=0&&Gh>=0)return 2;double il=1/Gh,ih=1/Gl; /* 1/G_y range, G_y one sign */
  double gx[2]={-fh+Q->l,-fl+Q->h},gh_[2]={yl-e->h,yh-e->l},ge[2]={fl-h->h,fh-h->l},gq[2]={x->l-yh,x->h-yl};double s=0;
  for(int i=0;i<D3;i++){double p,q,S=0,T=0;im(gx[0],gx[1],x->a[i],x->b[i],&p,&q);S+=p;T+=q;im(gh_[0],gh_[1],h->a[i],h->b[i],&p,&q);S+=p;T+=q;im(ge[0],ge[1],e->a[i],e->b[i],&p,&q);S+=p;T+=q;im(gq[0],gq[1],Q->a[i],Q->b[i],&p,&q);S+=p;T+=q;im(-T,-S,il,ih,&y->a[i],&y->b[i]);s+=mx(fabs(y->a[i]),fabs(y->b[i]))*dx[i];}
  s=s*(1+1e-9)+1e-12;if(s<=rad){y->c=yc;y->l=yc-s;y->h=yc+s;return clip(y,0,1);}rad=mx(1.5*s,1.5*rad);if(rad>1)return 2;}
 return 2;}
/* 0 infeasible, 1 ok (cl = closure), 2 split */
static int eval(int f,const double*lo,const double*hi,I*cl){I in[3];for(int i=0;i<3;i++){I*r=&in[i];*r=cst(.5*(lo[i]+hi[i]));dx[i]=.5*(hi[i]-lo[i])*(1+1e-15);r->l=lo[i];r->h=hi[i];r->a[i]=r->b[i]=1;}
 I D=in[0],e=in[1],r=in[2],De=mul(&D,&e),B=lin(&D,-1,&D,0,100),iB=inv(&B),nw=lin(&De,-1,&De,0,100*ZF),w=mul(&nw,&iB);if(!clip(&w,0,1))return 0;
 I h7=fun(3*7+1,&e),h8=fun(24,&e),r1=lin(&r,1,&r,0,1),p=mul(&r1,&h7),q2=mul(&r,&h8),q=lin(&p,1,&q2,-1,0),Dq=mul(&D,&q),nq=lin(&Dq,-1,&Dq,0,100*HFM),Qs=mul(&nq,&iB);
 I y=e;for(int n=6;n>=0;n--){I x=fun(3*(n+1),&y),h=fun(3*(n+1)+2,&y),z;if(!clip(&x,0,1))return 0;int s=step(3*n+1,&x,&h,n>=f?&e:&w,n>=f?&q:&Qs,&z);if(s!=1)return s;y=z;}
 I x=fun(0,&y);*cl=lin(&x,1,&w,-1,0);return 1;}
typedef struct{double lo[3],hi[3];}Bx;
int main(int c,char**v){int f=atoi(v[1]);double tg=atof(v[2]),TL=atof(v[3]);static Bx st[4000000];long ns=1,n=0,ni=0,no=0,nl=0,sm=0;st[0]=(Bx){{50,.95,.1},{80,1,.95}};double W[3]={30,.05,.85};time_t t0=time(0);double worst=1e9,bestf=1e9,bx[3]={0},V=0;
 if(c>4){ /* check mode: read boxes+points from stdin, print closure range */ double a[3],b[3];while(scanf("%lf %lf %lf %lf %lf %lf",a,a+1,a+2,b,b+1,b+2)==6){I cl;int s=eval(f,a,b,&cl);printf("%d %.17g %.17g %.17g\n",s,s==1?cl.l:0,s==1?cl.h:0,s==1?cl.c:0);}return 0;}
 while(ns){Bx x=st[--ns];n++;if((n&4095)==0&&time(0)-t0>TL)break;double vol=1;for(int i=0;i<3;i++)vol*=(x.hi[i]-x.lo[i])/W[i];
  /* objective cut: 50 r - D < tg */
  double rh=(tg+x.hi[0])/50,Dl=50*x.lo[2]-tg;if(x.lo[2]>=rh||Dl>=x.hi[0]){no++;V+=vol;continue;}x.hi[2]=mn(x.hi[2],rh);x.lo[0]=mx(x.lo[0],Dl);
  I cl;int s=eval(f,x.lo,x.hi,&cl);if(s==0){ni++;V+=vol;continue;}
  int bi=0;double bv=-1;double sc[3];for(int i=0;i<3;i++)sc[i]=(x.hi[i]-x.lo[i])/W[i];
  if(s==1){if(cl.l>1e-10||cl.h<-1e-10){ni++;V+=vol;continue;}
   if(fabs(cl.c)<1e-6){double o=50*.5*(x.lo[2]+x.hi[2])-.5*(x.lo[0]+x.hi[0]);if(o<bestf){bestf=o;for(int i=0;i<3;i++)bx[i]=.5*(x.lo[i]+x.hi[i]);}}
   /* Lagrangian bound: obj - lam*closure */
   double g=.5*(cl.a[2]+cl.b[2]);if(cl.a[2]*cl.b[2]>0){double lam=50/g,o[3]={-1,0,50},L=50*.5*(x.lo[2]+x.hi[2])-.5*(x.lo[0]+x.hi[0])-lam*cl.c;for(int i=0;i<3;i++){double a,b;im(cl.a[i],cl.b[i],-lam,-lam,&a,&b);double m=mx(fabs(a+o[i]),fabs(b+o[i]))*dx[i];L-=m;sc[i]=m;}if(L-1e-9>=tg){nl++;V+=vol;continue;}}
   else for(int i=0;i<3;i++)sc[i]=mx(fabs(cl.a[i]),fabs(cl.b[i]))*dx[i];}
  double mw=0;for(int i=0;i<3;i++){mw=mx(mw,(x.hi[i]-x.lo[i])/W[i]);}
  for(int i=0;i<3;i++)if(sc[i]>bv&&(x.hi[i]-x.lo[i])/W[i]>1e-3*mw){bv=sc[i];bi=i;}
  if(mw<1e-7){sm++;double o=50*x.lo[2]-x.hi[0];worst=mn(worst,o);continue;}
  double m=.5*(x.lo[bi]+x.hi[bi]);Bx y=x;y.lo[bi]=m;x.hi[bi]=m;if(ns+2>4000000){puts("stack full");return 1;}st[ns++]=y;st[ns++]=x;}
 printf("feed %d target %.6f %s nodes %ld closure-excluded %ld objective %ld lagrangian %ld small %ld (worst %.6f) left %ld near-feasible best %.6f at %.6f %.6f %.6f time %lds\n",f,tg,(!ns&&!sm)?"PROVED":"UNFINISHED",n,ni,no,nl,sm,worst,ns,bestf,bx[0],bx[1],bx[2],(long)(time(0)-t0));return 0;}
