// ghg.cpp: lower bounds of min over vehicle designs of the greenhouse cost per mile over a range of daily distances. stdin: polynomials then queries "a1 b1 a2 b2" (fuel range, battery range)
#include <cstdio>
#include <cmath>
#include <vector>
#include <queue>
#include <algorithm>
#include <thread>
#include <atomic>
#include <random>
using namespace std; typedef double D;
struct I{D l,h;}; static inline I op(I a,I b){return{a.l+b.l,a.h+b.h};} static inline I sc(D c,I a){return c>=0?I{c*a.l,c*a.h}:I{c*a.h,c*a.l};}
static inline I mu(I a,I b){D p=a.l*b.l,q=a.l*b.h,r=a.h*b.l,s=a.h*b.h; return{min(min(p,q),min(r,s)),max(max(p,q),max(r,s))};} static inline I in(I a){return{1/a.h,1/a.l};}
struct Poly{ D c[4][4][4]={}; D v(const D*x,int a,int b,int d)const{ D s=0; for(int i=a;i<4;i++)for(int j=b;i+j<4;j++)for(int k=d;i+j+k<4;k++){ D t=c[i][j][k]; if(t==0)continue; for(int m=0;m<a;m++)t*=i-m; for(int m=0;m<b;m++)t*=j-m; for(int m=0;m<d;m++)t*=k-m; for(int m=a;m<i;m++)t*=x[0]; for(int m=b;m<j;m++)t*=x[1]; for(int m=d;m<k;m++)t*=x[2]; s+=t;} return s;} };
struct Ev{ D v,g[3]; I V,G[3]; };
static void eval(const Poly&P,const D*x,const D*r,Ev&e){ D H[3][3],T; e.v=P.v(x,0,0,0); int u[3]; D ra=0; 
  for(int i=0;i<3;i++){u[0]=u[1]=u[2]=0;u[i]++; e.g[i]=P.v(x,u[0],u[1],u[2]); ra+=fabs(e.g[i])*r[i];}
  for(int i=0;i<3;i++)for(int j=i;j<3;j++){u[0]=u[1]=u[2]=0;u[i]++;u[j]++;H[i][j]=H[j][i]=P.v(x,u[0],u[1],u[2]);}
  D rg[3]={0,0,0}; for(int i=0;i<3;i++)for(int j=0;j<3;j++){ rg[i]+=fabs(H[i][j])*r[j]; ra+=.5*fabs(H[i][j])*r[i]*r[j]; }
  for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++){u[0]=u[1]=u[2]=0;u[i]++;u[j]++;u[k]++;T=fabs(P.v(x,u[0],u[1],u[2])); rg[i]+=.5*T*r[j]*r[k]; ra+=T/6*r[i]*r[j]*r[k];}
  e.V={e.v-ra,e.v+ra}; for(int i=0;i<3;i++)e.G[i]={e.g[i]-rg[i],e.g[i]+rg[i]}; }
static const D cc=33.7894914681534,rr=2.9595e-2; static inline D M(D s){return cc-exp(-rr*s)*(cc+s);} static inline D N(D s){return 1-exp(-rr*s);}
static inline D Amin(D E,D a,D b){ if(b<=a)return 0; if(E>=b)return M(b)-M(a); if(E<=a)return E*(N(b)-N(a)); return M(E)-M(a)+E*(N(b)-N(E)); }   // int min(x,E)
static inline D Bpos(D E,D a,D b){ if(b<=a)return 0; return M(b)-M(a)-Amin(E,a,b);} static inline D Tail(D E,D a,D b){ D l=max(a,E); return b>l?N(b)-N(l):0; }
static const D FE=.854659090909091,FG=11.34,W0=1.81052631578947e-2,WC=3.458e-2,KB=1.728e-2,BASE=5.66666666666667e-2,U=.6;
Poly P4,P5,P84,P85,P86,P6,P7;
struct Q{D a1,b1,a2,b2;};
static D x9f(D p4,D x6,D x7,D x2,D E){ D s=U*(W0*p4+WC*x6),t=U*WC*x7,k=KB*x2; if(s<=k) return 0; if(t>=k) return 1e9; return (s-t)*E/(k-t);} 
static D cost(const Q&q,D p4,D p5,D x6,D x7,D x2,D E,D m1,D m2){ D f=(FE*p4*Amin(E,q.a1,q.b1)+FG*p5*Bpos(E,q.a1,q.b1))/m1; D z=min(max(x9f(p4,x6,x7,x2,E),q.a2),q.b2); D w=U*((W0*p4+WC*x6)*Amin(E,q.a2,z)+WC*x7*Bpos(E,q.a2,z))+KB*x2*(M(q.b2)-M(z)); return BASE+f+w/m2; }
struct Box{D lb;D l[4],h[4];}; struct Cmp{bool operator()(const Box&a,const Box&b)const{return a.lb>b.lb;}};
struct Res{D lb,ub;long n;D x[4];};

static D AL=11.0001, BL=.3199;
static D bound(const Q&q,D m1,D m2,const Box&B,D&ub,D*xb,int&bd){
  D c[4],r[4]; for(int i=0;i<4;i++){c[i]=.5*(B.l[i]+B.h[i]);r[i]=.5*(B.h[i]-B.l[i]);} const D S=21.6; D best=-1e9; { const D w0[4]={.526,1.154,.8,.8}; D bw=-1; for(int i=0;i<4;i++) if(r[i]/w0[i]>bw){bw=r[i]/w0[i];bd=i;} }
  Ev e4,e5,a,b,g,e6,e7; eval(P4,c,r,e4);eval(P5,c,r,e5);eval(P84,c,r,a);eval(P85,c,r,b);eval(P86,c,r,g);eval(P6,c,r,e6);eval(P7,c,r,e7);
  if(a.V.l>AL||b.V.l>AL||g.V.h<BL) return 1e9;
  I X2={B.l[2],B.h[2]},X3={B.l[3],B.h[3]};
  { I X4={max(e4.V.l,4.9),min(e4.V.h,5.5)},X5={max(e5.V.l,55.),min(e5.V.h,63.)},X6={max(e6.V.l,.296),e6.V.h},X7={max(e7.V.l,.1347),e7.V.h}; if(X4.l>X4.h||X5.l>X5.h) return 1e9;
    I E=sc(S,mu(mu(X2,X3),X4)); E.l=max(E.l,0.);E.h=min(E.h,90.); if(E.l>E.h) return 1e9; I p4=in(X4),p5=in(X5); D Ef=FE*p4.l<FG*p5.l?E.h:E.l; auto fu=[&](D e){return (FE*p4.l*Amin(e,q.a1,q.b1)+FG*p5.l*Bpos(e,q.a1,q.b1))/m1;}; best=fu(Ef)+cost(q,p4.l,p5.l,X6.l,X7.l,X2.l,E.l,m1,m2)-fu(E.l); }
  I X4=e4.V,X5=e5.V,X6=e6.V,X7=e7.V; if(X4.l<3||X5.l<30||X6.l<.05||X7.l<.02) return best;
  I E=sc(S,mu(mu(X2,X3),X4)); I p4=in(X4),p5=in(X5); auto Lv=[&](const D*y,const D*la,bool chk){ D v4=P4.v(y,0,0,0),v5=P5.v(y,0,0,0),va=P84.v(y,0,0,0),vb=P85.v(y,0,0,0),vg=P86.v(y,0,0,0),v6=P6.v(y,0,0,0),v7=P7.v(y,0,0,0),Ec=S*y[2]*y[3]*v4; D F=cost(q,1/v4,1/v5,v6,v7,y[2],Ec,m1,m2); if(chk&&va<=AL&&vb<=AL&&vg>=BL&&v4>=4.9&&v4<=5.5&&v5>=55&&v5<=63&&Ec<=90&&F<ub){ub=F;for(int i=0;i<4;i++)xb[i]=y[i];} return F+la[0]*(va-AL)+la[1]*(vb-AL)+la[2]*(BL-vg); };
  auto cl=[&](D z){return min(max(z,q.a2),q.b2);}; D Zl=cl(x9f(p4.l,X6.l,X7.l,X2.h,E.l)),Zh=cl(x9f(p4.h,X6.h,X7.h,X2.l,E.h));
  I D4={FE*Amin(E.l,q.a1,q.b1)/m1+U*W0*Amin(E.l,q.a2,Zl)/m2, FE*Amin(E.h,q.a1,q.b1)/m1+U*W0*Amin(E.h,q.a2,Zh)/m2}, D5={FG*Bpos(E.h,q.a1,q.b1)/m1,FG*Bpos(E.l,q.a1,q.b1)/m1}, D6={U*WC*Amin(E.l,q.a2,Zl)/m2,U*WC*Amin(E.h,q.a2,Zh)/m2}, D7={U*WC*Bpos(E.h,q.a2,Zl)/m2,U*WC*Bpos(E.l,q.a2,Zh)/m2}, D2={KB*(M(q.b2)-M(Zh))/m2,KB*(M(q.b2)-M(Zl))/m2};
  I T1={Tail(E.h,q.a1,q.b1)/m1,Tail(E.l,q.a1,q.b1)/m1},T2={Tail(E.h,q.a2,Zl)/m2,Tail(E.l,q.a2,Zh)/m2}, s1={FE*p4.l-FG*p5.h,FE*p4.h-FG*p5.l}, s2={U*(W0*p4.l+WC*X6.l-WC*X7.h),U*(W0*p4.h+WC*X6.h-WC*X7.l)}; I DE=op(mu(s1,T1),mu(s2,T2)),ip4=mu(p4,p4),ip5=mu(p5,p5),G[4];
  for(int j=0;j<3;j++){ I t=op(sc(-1,mu(D4,mu(ip4,e4.G[j]))),sc(-1,mu(D5,mu(ip5,e5.G[j])))); t=op(t,op(mu(D6,e6.G[j]),mu(D7,e7.G[j]))); I de=mu(X2,e4.G[j]); if(j==2){de=op(de,X4);t=op(t,D2);} G[j]=op(t,mu(DE,sc(S,mu(X3,de)))); } G[3]=mu(DE,sc(S,mu(X2,X4)));
  D gm[3],w[3],bl[3]={0,0,0},bs=1e300; for(int j=0;j<3;j++){gm[j]=.5*(G[j].l+G[j].h);w[j]=r[j]+1e-9;} auto gr=[&](int k,int j){return (k==0?a.g[j]:k==1?b.g[j]:-g.g[j])*w[j];};
  for(int S_=0;S_<8;S_++){ int id[3],n=0; for(int k=0;k<3;k++)if(S_>>k&1)id[n++]=k; D A[3][3],y[3]; for(int i=0;i<n;i++){for(int k=0;k<n;k++){A[i][k]=0;for(int j=0;j<3;j++)A[i][k]+=gr(id[i],j)*gr(id[k],j);} A[i][i]=A[i][i]*(1+1e-9)+1e-300; y[i]=0;for(int j=0;j<3;j++)y[i]-=gr(id[i],j)*gm[j]*w[j];}
    bool ok=true; for(int i=0;i<n;i++) for(int k=i+1;k<n;k++){D f=A[k][i]/A[i][i];for(int j=i;j<n;j++)A[k][j]-=f*A[i][j];y[k]-=f*y[i];} for(int i=n-1;i>=0;i--){for(int k=i+1;k<n;k++)y[i]-=A[i][k]*y[k];y[i]/=A[i][i]; if(!(y[i]>=0&&y[i]<1e3))ok=false;} if(!ok)continue; D res=0; for(int j=0;j<3;j++){D t=gm[j]*w[j];for(int i=0;i<n;i++)t+=y[i]*gr(id[i],j);res+=t*t;} if(res<bs*(1-1e-9)-1e-40){bs=res;bl[0]=bl[1]=bl[2]=0;for(int i=0;i<n;i++)bl[id[i]]=y[i];} }
  for(int rep=0;rep<2;rep++){ D la[3]={rep?0:bl[0],rep?0:bl[1],rep?0:bl[2]}; I L[4]; for(int j=0;j<3;j++)L[j]=op(op(G[j],sc(la[0],a.G[j])),op(sc(la[1],b.G[j]),sc(-la[2],g.G[j]))); L[3]=G[3]; D y[4],ded=0,bw=-1; for(int i=0;i<4;i++){ y[i]=c[i]; if(L[i].l>=0)y[i]=B.l[i]; else if(L[i].h<=0)y[i]=B.h[i]; else ded+=r[i]*max(L[i].h,-L[i].l); D t=r[i]*max(fabs(L[i].h),fabs(L[i].l))*((L[i].l>=0||L[i].h<=0)?.1:1.); if(rep==0&&t>bw){bw=t;bd=i;} }
    D v=Lv(y,la,true)-ded; best=max(best,v); if(rep==0) Lv(c,la,true); }
  return best; }
static Res run(const Q&q,D tol,long maxn,D ub0){ D m1=M(q.b1)-M(q.a1),m2=M(q.b2)-M(q.a2); Res R; R.ub=ub0; R.n=0; for(int i=0;i<4;i++)R.x[i]=0; priority_queue<Box,vector<Box>,Cmp> H; Box B={0,{.526315789473684,.961538461538462,.2,0.},{1.05263157894737,2.11538461538462,1.,.8}}; int bd=0; B.lb=0; H.push(B);
  while(!H.empty()){ Box b=H.top(); if(b.lb>=R.ub*(1-tol)||R.n>=maxn){R.lb=min(b.lb,R.ub);return R;} H.pop(); int d; D t=bound(q,m1,m2,b,R.ub,R.x,d); R.n++; if(t>=1e8) continue; b.lb=max(b.lb,t); if(b.lb>=R.ub*(1-tol)){ H.push(b); 
        // re-queued with its final bound; if it is the least it ends the search
        continue; }
      Box u=b; D m=.5*(b.l[d]+b.h[d]); u.h[d]=m; b.l[d]=m; H.push(u);H.push(b);} R.lb=R.ub<1e8?R.ub*(1-tol):1e9; return R; }
int main(int argc,char**v){ int nt=atoi(v[1]); D tol=atof(v[2]); long mx=atol(v[3]); Poly*PP[7]={&P4,&P5,&P84,&P85,&P86,&P6,&P7}; for(int p=0;p<7;p++){int n; if(scanf("%d",&n)!=1)return 1; for(int t=0;t<n;t++){int i,j,k;D c; if(scanf("%d %d %d %lf",&i,&j,&k,&c)!=4)return 1; PP[p]->c[i][j][k]=c;}} if(scanf("%lf %lf",&AL,&BL)!=2)return 1; if(argc>4){ mt19937_64 g(7); uniform_real_distribution<D> u(0,1); D lo[4]={.526315789473684,.961538461538462,.2,0.},hi[4]={1.05263157894737,2.11538461538462,1.,.8}; long nb=0,bad=0,inf=0; D tight=1e9; for(long it=0;it<atol(v[4]);it++){ D y[4],r0[3]={0,0,0}; for(int i=0;i<4;i++)y[i]=lo[i]+(hi[i]-lo[i])*u(g); if(it%2)y[3]=.8; Ev e4,e5,a,b,gg,e6,e7; eval(P4,y,r0,e4);eval(P5,y,r0,e5);eval(P84,y,r0,a);eval(P85,y,r0,b);eval(P86,y,r0,gg);eval(P6,y,r0,e6);eval(P7,y,r0,e7); D E=21.6*y[2]*y[3]*e4.v; if(a.v>AL||b.v>AL||gg.v<BL||e4.v<4.9||e4.v>5.5||e5.v<55||e5.v>63||E>90)continue; D s1=200*u(g),s2=200*u(g); if(s1>s2)swap(s1,s2); if(s2-s1<.01)continue; Q q={s1,s2,s1,s2}; D m=M(s2)-M(s1),co=cost(q,1/e4.v,1/e5.v,e6.v,e7.v,y[2],E,m,m); Box B; D f=pow(u(g),4)*.6; for(int i=0;i<4;i++){D w=(hi[i]-lo[i])*f; D t=u(g);B.l[i]=max(lo[i],y[i]-t*w);B.h[i]=min(hi[i],y[i]+(1-t)*w);} D ub=1e9,xb[4];int bd; D lb=bound(q,m,m,B,ub,xb,bd); nb++; if(lb>co+1e-12){bad++; if(bad<4)fprintf(stderr,"BAD lb %.12g cost %.12g width %g\n",lb,co,f);} if(f<1e-3)tight=min(tight,co-lb); if(ub<co)inf++; } printf("random designs %ld bound above true cost %ld, least slack on small boxes %.2e\n",nb,bad,tight); return 0; }
 vector<Q> q; Q t; while(scanf("%lf %lf %lf %lf",&t.a1,&t.b1,&t.a2,&t.b2)==4)q.push_back(t); vector<Res> R(q.size()); atomic<size_t> nx{0}; vector<thread> T; for(int i=0;i<nt;i++)T.emplace_back([&]{for(size_t k;(k=nx++)<q.size();)R[k]=run(q[k],tol,mx,.2473608574597);}); for(auto&x:T)x.join(); for(auto&r:R)printf("%.15g %.15g %ld %.9g %.9g %.9g %.9g\n",r.lb,r.ub,r.n,r.x[0],r.x[1],r.x[2],r.x[3]); }
