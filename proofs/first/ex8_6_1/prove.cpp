// prove.cpp: PROOF that  s(T) = [V(a)+V(b)+V(c)]/(N-2) - G(T) - (c0-delta) >= 0 for every triangle with sides a<=b<=c (degenerate ones included).  ./prove cert.txt delta [seconds]
// Then the energy of N points is >= (c0-delta) N(N-1)(N-2)/6 (see search.py for G).  Interval arithmetic: rounding mode upward, lower ends stored negated; exp widened by 1e-14.
// Coordinates (a,b,u): u = cosine of the angle between a and b, c^2=a^2+b^2-2abu.  Regions: 1. a small (lj) or b small (morse): crude bounds. 2. b>=RF: functions of b and c are intervals near their limits.  3. the rest: branch and bound with second-order Taylor bounds.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cfenv>
#include <vector>
#include <string>
#include <cstring>
#include <algorithm>
#include <ctime>
#pragma STDC FENV_ACCESS ON
struct I{ double n,h; I():n(0),h(0){} I(double x):n(-x),h(x){} I(double l,double u):n(-l),h(u){} double lo()const{return -n;} double hi()const{return h;} };   // n = -lower end
static inline I raw(double n,double h){ I r; r.n=n; r.h=h; return r; }
static inline I operator+(I a,I b){ return raw(a.n+b.n,a.h+b.h); }
static inline I operator-(I a){ return raw(a.h,a.n); }
static inline I operator-(I a,I b){ return raw(a.n+b.h,a.h+b.n); }
static inline double mx(double a,double b){ return a>b?a:b; }
static inline I operator*(I a,I b){ double al=-a.n,bl=-b.n; double h=mx(mx(a.h*b.h,al*bl),mx(a.h*bl,al*b.h)); double n=mx(mx((-a.h)*b.h,(-al)*bl),mx((-a.h)*bl,(-al)*b.h)); return raw(n,h); }
static inline I inv(I a){ if(a.lo()<=0) return raw(INFINITY,INFINITY); return raw((-1.0)/a.h,1.0/a.lo()); }      // positive arguments only
static inline I sq(I a){ I r=a*a; if(r.n>0) { double m=std::max(a.h,a.n); if(a.lo()<=0&&a.h>=0) r=raw(0.0,m*m);} return r; }
static inline I exp_(I a){ double l=std::exp(a.lo()),h=std::exp(a.h); I w(-1e-14,1e-14); I L=I(l)+I(l)*w,H=I(h)+I(h)*w; return raw(L.lo()<0?0.0:L.n,H.h); }
static inline I sqrt_(I a){ if(a.lo()<=0) return raw(0.0,std::sqrt(a.h)); double s=std::sqrt(a.lo()); return raw(-(s*(1-4e-16)),std::sqrt(a.h)); }     // s was rounded up by at most one unit
static double wid(I a){ return a.h+a.n; } static double mag(I a){ return std::max(a.h,a.n); }
struct J{ I v,g[3],h[6]; };        // value, gradient, Hessian (00,01,02,11,12,22)
static const int ix[3][3]={{0,1,2},{1,3,4},{2,4,5}};
static J cst(I c){ J r; r.v=c; return r; }
static J operator+(const J&a,const J&b){ J r; r.v=a.v+b.v; for(int i=0;i<3;i++) r.g[i]=a.g[i]+b.g[i]; for(int i=0;i<6;i++) r.h[i]=a.h[i]+b.h[i]; return r; }
static J operator-(const J&a,const J&b){ J r; r.v=a.v-b.v; for(int i=0;i<3;i++) r.g[i]=a.g[i]-b.g[i]; for(int i=0;i<6;i++) r.h[i]=a.h[i]-b.h[i]; return r; }
static J operator*(I c,const J&a){ J r; r.v=c*a.v; for(int i=0;i<3;i++) r.g[i]=c*a.g[i]; for(int i=0;i<6;i++) r.h[i]=c*a.h[i]; return r; }
static J operator*(const J&a,const J&b){ J r; r.v=a.v*b.v; for(int i=0;i<3;i++) r.g[i]=a.v*b.g[i]+a.g[i]*b.v; for(int i=0;i<3;i++) for(int j=i;j<3;j++) r.h[ix[i][j]]=a.v*b.h[ix[i][j]]+a.h[ix[i][j]]*b.v+a.g[i]*b.g[j]+a.g[j]*b.g[i]; return r; }
static J fun(const J&a,I f,I d,I e){ J r; r.v=f; for(int i=0;i<3;i++) r.g[i]=d*a.g[i]; for(int i=0;i<3;i++) for(int j=i;j<3;j++) r.h[ix[i][j]]=d*a.h[ix[i][j]]+e*(i==j?sq(a.g[i]):a.g[i]*a.g[j]); return r; }      // f(a) with f'=d, f''=e
static J Jexp(const J&a){ I e=exp_(a.v); return fun(a,e,e,e); }
static J Jinv(const J&a){ I i=inv(a.v),i2=i*i; return fun(a,i,-i2,I(2)*i2*i); }
int kind,N,L,M,NS; double R,c0,delta; std::vector<double> sg,as; struct Mat{int m,k; std::vector<double> a;}; std::vector<Mat> H;
static J jsq(const J&a){ J r=a*a; r.v=sq(a.v); return r; }
// univariate functions of r^2 (=s): t=exp(-s/R^2) etc., as 1-variable jets embedded into 3 variables
struct U{ std::vector<J> psi; J V,ga; };       // psi: all columns of all l, V: energy, ga: sum a_s exp(-s/(2 s^2))
static I iR2,Tg[16];
static J morse(const J&r){ J e=Jexp(cst(3)-I(3)*r); J y=cst(1)-e; J v=y*y-cst(1); return v; }
static void radial(const J&s,U&o,bool wantV=true,const J*side=nullptr){
  J t=Jexp((-iR2)*s); J x=I(2)*t-cst(1); std::vector<J> C(M); C[0]=cst(1); if(M>1) C[1]=x; for(int m=2;m<M;m++) C[m]=I(2)*(x*C[m-1])-C[m-2];
  std::vector<J> D(M-1); for(int m=0;m<M-1;m++) D[m]=t*C[m];
  o.psi.clear(); for(int l=0;l<=L;l++) for(int k=0;k<H[l].k;k++){ J p=cst(0); for(int m=0;m<H[l].m;m++) p=p+I(H[l].a[m*H[l].k+k])*(l?D[m]:C[m]); o.psi.push_back(p); }
  o.ga=cst(0); for(int q=0;q<NS;q++) if(as[q]>0) o.ga=o.ga+I(as[q])*Jexp((-Tg[q])*s);
  if(!wantV) return;
  if(kind==0){ J i=Jinv(s); J i3=i*(i*i); o.V=i3*i3-I(2)*i3; }
  else if(side) o.V=morse(*side); else { I rr=sqrt_(s.v); I ri=inv(rr); J r=fun(s,rr,I(0.5)*ri,I(-0.25)*ri*ri*ri); J e=Jexp(cst(3)-I(3)*r); J y=cst(1)-e; o.V=y*y-cst(1); } }
static void legendre(const J&x,std::vector<J>&P){ P.resize(L+1); P[0]=cst(1); if(L>0) P[1]=x; for(int l=2;l<=L;l++) P[l]=(I(1)*inv(I(l)))*(I(2*l-1)*(x*P[l-1])-I(l-1)*P[l-2]); }
static I SH;      // the constant part: c0-delta + N/NT*sum a_s
static J combine(const U&A,const U&B,const U&C,const std::vector<J>&Pab,const std::vector<J>&Pac,const std::vector<J>&Pbc){
  J G=cst(0),D=cst(0); size_t q=0; for(int l=0;l<=L;l++){ J x=cst(0),y=cst(0),z=cst(0); for(int k=0;k<H[l].k;k++,q++){ x=x+A.psi[q]*B.psi[q]; y=y+A.psi[q]*C.psi[q]; z=z+B.psi[q]*C.psi[q]; D=D+jsq(A.psi[q])+jsq(B.psi[q])+jsq(C.psi[q]); }
    if(l==0) G=G+x+y+z; else G=G+Pab[l]*x+Pac[l]*y+Pbc[l]*z; }
  I w=inv(I(N-2)); return w*(A.V+B.V+C.V)-I(2)*G-(I(2)*w)*(D+A.ga+B.ga+C.ga)-cst(SH); }
static J slack(I a,I b,I u){ J ja=cst(a),jb=cst(b),ju=cst(u); ja.g[0]=I(1); jb.g[1]=I(1); ju.g[2]=I(1); J sa=jsq(ja),sb=jsq(jb),ab=ja*jb; J sc=sa+sb-I(2)*(ab*ju);
  // c>=b in the region that counts; the enclosure of c^2 is cut only from below at 0 (then the cell is split)
  if(sc.v.lo()<=0||(kind==0&&sa.v.lo()<=0)) { J r; I all(-INFINITY,INFINITY); r.v=all; for(auto&x:r.g) x=all; for(auto&x:r.h) x=all; return r; }
  U A,B,C; radial(sa,A,true,&ja); radial(sb,B,true,&jb); radial(sc,C); I cc=sqrt_(sc.v),ci=inv(cc); J ic=fun(sc,ci,I(-0.5)*ci*ci*ci,I(0.75)*ci*ci*ci*ci*ci); std::vector<J> P,Q,W; legendre(ju,P); legendre((ja-jb*ju)*ic,Q); legendre((jb-ja*ju)*ic,W); return combine(A,B,C,P,Q,W); }
struct Cell{ double a0,a1,b0,b1,u0,u1; };
// is the symmetric interval matrix (order k) minus lam*1 positive definite?  leading minors in interval arithmetic
static bool pd(const I*h,double lam,int k){ I a=h[0]-I(lam),b=h[1],c=h[2],d=h[3]-I(lam),e=h[4],f=h[5]-I(lam); if(!(a.lo()>0)) return false; I m2=a*d-sq(b); if(!(m2.lo()>0)) return false; if(k==2) return true; I m3=a*(d*f-sq(e))-b*(b*f-c*e)+c*(b*e-c*d); return m3.lo()>0; }
static double lower(const Cell&q,int&dim,double&mid){ double am=.5*(q.a0+q.a1),bm=.5*(q.b0+q.b1),um=.5*(q.u0+q.u1); double h[3]={mx(q.a1-am,am-q.a0),mx(q.b1-bm,bm-q.b0),mx(q.u1-um,um-q.u0)};
  J p=slack(I(am),I(bm),I(um)); J w=slack(I(q.a0,q.a1),I(q.b0,q.b1),I(q.u0,q.u1)); mid=p.v.hi(); double f=p.v.lo(); double sc[3]={0,0,0}; bool fin=std::isfinite(f)&&std::isfinite(w.v.n)&&std::isfinite(w.v.h); for(int i=0;i<3;i++) fin=fin&&std::isfinite(p.g[i].n)&&std::isfinite(p.g[i].h); for(int i=0;i<6;i++) fin=fin&&std::isfinite(w.h[i].n)&&std::isfinite(w.h[i].h);
  if(!fin||!std::isfinite(mag(w.h[0]))||!std::isfinite(mag(w.h[3]))||!std::isfinite(mag(w.h[5]))||!std::isfinite(mag(w.h[1]))||!std::isfinite(mag(w.h[2]))||!std::isfinite(mag(w.h[4]))){ double r[3]={h[0],h[1],h[2]*bm}; dim=0; for(int i=1;i<3;i++) if(r[i]>r[dim]) dim=i; return -INFINITY; }
  double loss=0; for(int i=0;i<3;i++){ double g=mag(p.g[i])*h[i]; double dd=0.5*mx(w.h[ix[i][i]].n,0.0)*h[i]*h[i]; double o=0; for(int j=0;j<3;j++) if(j!=i) o+=0.5*mag(w.h[ix[i][j]])*h[i]*h[j]; loss+=g+dd+o; sc[i]=g+0.5*mag(w.h[ix[i][i]])*h[i]*h[i]+o; }
  double best=-(loss-f); dim=0; for(int i=1;i<3;i++) if(sc[i]>sc[dim]) dim=i;
  if(best<0&&f>0){       // quadratic lower bounds: g.x+x'Hx/2 >= -|g|^2/(2 lam) if H>=lam on the cell; variables scaled to unit half widths
    I s[3]={I(h[0]),I(h[1]),I(h[2])}; I g[3],K[6]; for(int i=0;i<3;i++) g[i]=p.g[i]*s[i]; for(int i=0;i<3;i++) for(int j=i;j<3;j++) K[ix[i][j]]=w.h[ix[i][j]]*(s[i]*s[j]);
    double t=std::min(-K[0].n,-K[3].n);
    for(int z=0;z<5&&t>0;z++){ double lam=t*(z==0?.8:z==1?.5:z==2?.25:z==3?.1:.03);
      if(pd(K,lam,3)){ I e=(sq(g[0])+sq(g[1])+sq(g[2]))*inv(I(2)*I(lam)); best=mx(best,-(e.h-f)); }
      if(pd(K,lam,2)){ I e=(sq(g[0])+sq(g[1]))*inv(I(2)*I(lam)); double o=mag(g[2])+mag(K[2])+mag(K[4])+0.5*mx(K[5].n,0.0); best=mx(best,-((e.h+o)-f)); } } }
  return best; }
int main(int ac,char**av){ fesetround(FE_UPWARD); FILE*f=fopen(av[1],"r"); char k[16]; if(fscanf(f,"%15s %d %d %d %lf %d",k,&N,&L,&M,&R,&NS)!=6) return 1; kind=strcmp(k,"lj")?1:0; fesetround(FE_TONEAREST); if(fscanf(f,"%lf",&c0)!=1) return 1; sg.resize(NS); as.resize(NS); for(int i=0;i<NS;i++){ if(fscanf(f,"%lf %lf",&sg[i],&as[i])!=2) return 1; if(as[i]<0) return 1; }
  H.resize(L+1); for(auto&h:H){ if(fscanf(f,"%d %d",&h.m,&h.k)!=2) return 1; h.a.resize(h.m*h.k); for(auto&x:h.a) if(fscanf(f,"%lf",&x)!=1) return 1; } fclose(f); for(int l=0;l<=L;l++) if(H[l].m!=(l?M-1:M)) return 1;
  delta=atof(av[2]); double TL=ac>3?atof(av[3]):600; double RF=9; fesetround(FE_UPWARD); iR2=inv(sq(I(R))); for(int i=0;i<NS;i++) Tg[i]=inv(I(2)*sq(I(sg[i])));
  I NT=I(double(N)*(N-1)*(N-2)/6), sa(0); for(double x:as) sa=sa+I(x); SH=I(c0)-I(delta)+I(N)*inv(NT)*sa; bool ok=true;
  // crude: sup over sides in sets A,B,C of G, with |P_l|<=1 and Cauchy per l
  // each |K_l(x,y)| <= (|psi_l(x)|^2+|psi_l(y)|^2)/2, so G <= 3*sup_r [ 2 sum_l |psi_l(r)|^2 + 2/(N-2)(sum_l |psi_l(r)|^2 + gaussians(r)) ]; the supremum over [0,r1] is taken over small intervals of r, plus r>=RF if asked for
  auto crude=[&](double r1,bool far){ double best=0; int n=4000; for(int i=0;i<=n;i++){ if(i==n&&!far) break; I r=i<n?I(-((-r1)*i/n),r1*(i+1)/n):I(r1,1e3); if(i<n) r=I(std::max(0.0,r1*i/n*(1-1e-14)),r1*(i+1)/n); U A; radial(cst(sq(r)),A,false); I p(0); for(auto&x:A.psi) p=p+sq(x.v); I g=I(2)*p+(I(2)*inv(I(N-2)))*(p+A.ga.v); best=std::max(best,g.h); } return 3*best; };
  double amin,bmin; 
  if(kind==0){ amin=.4; bmin=0; double G=crude(RF,true); I i=inv(I(.4)); I i3=i*i*i*i*i*i; I Va=i3*i3-I(2)*i3; I lo=(Va-I(2))*inv(I(N-2))-I(G)-SH; printf("a<0.4: V falls there, V(0.4)=%.0f, sup|G|<=%.2f, slack >= %.2f %s\n",Va.lo(),G,lo.lo(),lo.lo()>0?"ok":"FAILS"); ok&=lo.lo()>0; }
  else { amin=0; bmin=.03; double z=2*bmin*(1+1e-15); double G=crude(z,false); I e=exp_(I(3)-I(3)*I(z)); I y=I(1)-e; I Vz=sq(y)-I(1); I lo=I(3)*Vz*inv(I(N-2))-I(G)-SH; printf("b<%.2f: all sides <= %.2f, V falls there, sup|G|<=%.2f, slack >= %.2f %s\n",bmin,z,G,lo.lo(),lo.lo()>0?"ok":"FAILS"); ok&=lo.lo()>0; }
  // far region: b,c>=RF.  functions of b, c: s in [RF^2, BIG^2] gives t in [t(1000),t(RF)], and t(1000)=0 after rounding down
  { U F; J s=cst(I(RF*RF,1e6)); radial(s,F,false); I vt; if(kind==0){ I i=inv(I(RF*RF)); vt=I(-(2*(i*i*i).h),0.0);} else { I e=exp_(I(3)-I(3)*I(RF)); vt=I(-(2*e.h),0.0);} F.V=cst(vt); std::vector<J> P1(L+1); for(int l=0;l<=L;l++) P1[l]=cst(l?I(-1,1):I(1)); long nc=0; double mn=1e9; std::vector<std::pair<double,double>> S; for(int i=0;i<64;i++) S.push_back({amin+(RF-amin)*i/64,i==63?RF:amin+(RF-amin)*(i+1)/64}); bool fk=true;
    J inf=combine(F,F,F,P1,P1,P1); fk&=inf.v.lo()>0; double inflo=inf.v.lo();
    while(!S.empty()){ auto [p,q]=S.back(); S.pop_back(); nc++; double m=.5*(p+q),h=mx(q-m,m-p); auto ev=[&](I a){ J ja=cst(a); ja.g[0]=I(1); J s2=jsq(ja); if(kind==1&&s2.v.lo()<=0){ U A; radial(s2,A,false); I rr=sqrt_(s2.v); I e=exp_(I(3)-I(3)*rr); I y=I(1)-e; A.V=cst(sq(y)-I(1)); for(auto&x:A.psi) x=cst(x.v); A.ga=cst(A.ga.v); return combine(A,F,F,P1,P1,P1);} U A; radial(s2,A); return combine(A,F,F,P1,P1,P1); };
      J c=ev(I(m)),w=ev(I(p,q)); double lb=mx(w.v.lo(),-((mag(c.g[0])*h+0.5*mx(w.h[0].n,0.0)*h*h)-c.v.lo())); if(p==0) lb=w.v.lo(); if(lb>0){ mn=std::min(mn,lb); continue; } if(h<1e-7){ printf("far region FAILS at a=%.6f slack %.3e\n",m,c.v.lo()); fk=false; break; } S.push_back({p,m}); S.push_back({m,q}); }
    printf("b,c>=%.0f: %ld cells, all three far: slack >= %.2e %s\n",RF,nc,inflo,fk?"ok":"FAILS"); ok&=fk; }
  if(ac>4){ srand(atoi(av[4])); long bad=0,used=0,acc=0; auto rn=[&](){ return rand()/(double)RAND_MAX; }; for(int z=0;z<200000;z++){ double h=std::pow(10.,-3.2*rn()); Cell q; q.a0=rn()<.2?amin:amin+rn()*3; q.a1=q.a0+h*rn(); q.b0=std::max(q.a0,bmin)+(rn()<.3?0:rn()*2); q.b1=q.b0+h*rn(); q.u0=std::max(-1.0,.5-1.5*rn()); q.u1=std::min(1.0,q.u0+h*rn()); int d; double mid,lb=lower(q,d,mid); if(!(lb>-1e300)) continue; used++; if(lb>0) acc++;
      for(int y=0;y<6;y++){ double a=q.a0+(q.a1-q.a0)*(y==0?0:y==1?1:rn()),b=q.b0+(q.b1-q.b0)*(y==0?0:y==2?1:rn()),u=q.u0+(q.u1-q.u0)*(y==0?1:y==1?0:rn()); J p=slack(I(std::min(a,q.a1)),I(std::min(b,q.b1)),I(std::min(u,q.u1))); if(std::isfinite(p.v.hi())&&p.v.hi()<lb) bad++; } }
    printf("self test: cells with a bound %ld, accepted %ld, points below the bound %ld\n",used,acc,bad); }
  std::vector<Cell> S; int na=24,nu=8; for(int i=0;i<na;i++) for(int j=i;j<na;j++) for(int l=0;l<nu;l++){ auto g=[&](int q){ return amin+(RF-amin)*q/na; }; S.push_back({g(i),i==na-1?RF:g(i+1),mx(g(j),bmin),j==na-1?RF:g(j+1),-1+2.0*l/nu,-1+2.0*(l+1)/nu}); }
  long nc=0,leaf=0,nb=0; double hm=9; FILE*fb=fopen("bad.txt","w"); clock_t t0=clock(); double done=0;
  while(!S.empty()){ if((nc&1023)==0&&(double)(clock()-t0)/CLOCKS_PER_SEC>TL){ printf("time limit, open %zu\n",S.size()); ok=false; break; }
    Cell q=S.back(); S.pop_back(); if(q.a0>q.b1) continue; { I m=I(q.a1)*inv(I(2)*I(q.b0)); if(q.b0>0&&q.u0>m.h) continue; }        // outside a<=b, c>=b
    nc++; int d; double mid; double lb=lower(q,d,mid);
    if(lb>0){ leaf++; continue; }
    double w[3]={q.a1-q.a0,q.b1-q.b0,q.u1-q.u0}; if(mid<=0||w[d]<1e-6){ double am=.5*(q.a0+q.a1),bm=.5*(q.b0+q.b1),um=.5*(q.u0+q.u1); fprintf(fb,"%.9f %.9f %.9f\n",am,bm,std::sqrt(am*am+bm*bm-2*am*bm*um)); if(nb<5) printf("not proved near sides %.6f %.6f %.6f slack %.3e\n",am,bm,std::sqrt(am*am+bm*bm-2*am*bm*um),mid); nb++; ok=false; if(nb>2000) break; continue; }
    hm=std::min(hm,w[d]); Cell x=q,y=q; if(d==0) x.a1=y.a0=.5*(q.a0+q.a1); if(d==1) x.b1=y.b0=.5*(q.b0+q.b1); if(d==2) x.u1=y.u0=.5*(q.u0+q.u1); S.push_back(x); S.push_back(y); }
  fclose(fb); I B=(I(c0)-I(delta))*NT; printf("cells %ld leaves %ld smallest width %.1e not proved %ld  %.0fs\n",nc,leaf,hm,nb,(double)(clock()-t0)/CLOCKS_PER_SEC); if(ok) printf("PROVED: energy of %d atoms (%s) >= %.6f\n",N,k,B.lo()-5e-7); else printf("NOT PROVED (claimed %.6f)\n",B.lo()); }
