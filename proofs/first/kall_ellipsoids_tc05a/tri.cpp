// tri.cpp : C++ version of tri.py (see there for the bound).  tri T tau state threads seconds : branch and bound, resumable; tri probe T tau file : follows real packings, none may be excluded; tri dive T tau threads seconds : estimate of the size
// A cell is excluded only by a bound recomputed from the dual values: c0 + sum y_i b_i + sum_j min over the variable's range of (c-A'y)_j x_j (valid for ANY y<=0), or in the same way from a dual ray.
#include <bits/stdc++.h>
#include <thread>
#include <mutex>
#include <atomic>
using namespace std; typedef array<double,3> V3; const int NV=24,NC=57; const double A2[2][3]={{1,2.25,4},{.49,1,2.25}},AM[3]={1,.7,.6},RB=.6; const int PI_[3][2]={{0,1},{0,2},{1,2}}; double T,LT,TAU;
static inline double dot(const V3&a,const V3&b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];} static inline double nrm(const V3&a){return sqrt(dot(a,a));} static inline V3 cr(const V3&a,const V3&b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
struct M3{double m[3][3]; V3 row(int k)const{return {m[k][0],m[k][1],m[k][2]};} V3 tm(const V3&v)const{V3 r; for(int j=0;j<3;j++)r[j]=m[0][j]*v[0]+m[1][j]*v[1]+m[2][j]*v[2]; return r;} };
static M3 rotq(double x,double y,double z){ double s=1/(1+x*x+y*y+z*z); return {{{1-2*s*(y*y+z*z),2*s*(x*y-z),2*s*(x*z+y)},{2*s*(x*y+z),1-2*s*(x*x+z*z),2*s*(y*z-x)},{2*s*(x*z-y),2*s*(y*z+x),1-2*s*(x*x+y*y)}}}; }
static M3 mul(const M3&a,const M3&b){ M3 c; for(int i=0;i<3;i++)for(int j=0;j<3;j++){c.m[i][j]=0; for(int k=0;k<3;k++)c.m[i][j]+=a.m[i][k]*b.m[k][j];} return c; }
static V3 supp(int i,const V3&v){ V3 x={A2[i][0]*v[0],A2[i][1]*v[1],A2[i][2]*v[2]}; double s=sqrt(dot(v,x)); return {x[0]/s,x[1]/s,x[2]/s}; }
static double err(const V3&d,const V3&w,double rho){ double x=nrm(cr(w,d)),q=nrm(d)*nrm(w); return min(rho*rho*(dot(d,w)+q)+2*rho*rho*rho*x,2*q+2*rho*x); }
// small dense dual simplex; every variable and slack has two finite bounds.  Its results are only suggestions: bounds are recomputed by Node::safe
struct Lp{ static const int MR=400; alignas(64) double t[MR][NV]; double xb[MR],xn[NV],d[NV],lo[NV+MR],hi[NV+MR],bb[MR]; int B[MR],N[NV]; char up[NV]; int m=0; double rayv[MR];
  void init(const double*l,const double*u){ m=0; for(int j=0;j<NV;j++){lo[j]=l[j];hi[j]=max(l[j],u[j]);N[j]=j;xn[j]=lo[j];up[j]=0;d[j]=0;} }
  void add(const double*a,double b){ double r[NV]={0},v=b,mn=0; for(int j=0;j<NV;j++){ mn+=min(a[j]*lo[j],a[j]*hi[j]); if(N[j]<NV){ r[j]+=a[N[j]]; v-=a[N[j]]*xn[j]; } } for(int i=0;i<m;i++) if(B[i]<NV&&a[B[i]]!=0){ double q=a[B[i]]; v-=q*xb[i]; for(int j=0;j<NV;j++) r[j]-=q*t[i][j]; }
    for(int j=0;j<NV;j++)t[m][j]=r[j]; xb[m]=v; B[m]=NV+m; lo[NV+m]=0; hi[NV+m]=max(1.,b-mn+1); m++; }
  void cost(const double*c){ for(int j=0;j<NV;j++)d[j]=N[j]<NV?c[N[j]]:0; for(int i=0;i<m;i++) if(B[i]<NV&&c[B[i]]!=0){ double q=c[B[i]]; for(int j=0;j<NV;j++)d[j]-=q*t[i][j]; } for(int j=0;j<NV;j++){ bool u=d[j]<0; if(fabs(d[j])<1e-12)continue; if(u!=(bool)up[j]) flip(j); } }
  void flip(int j){ double nv=up[j]?lo[N[j]]:hi[N[j]],dl=nv-xn[j]; if(dl!=0) for(int i=0;i<m;i++)xb[i]-=t[i][j]*dl; xn[j]=nv; up[j]^=1; }
  // 1 optimal, 0 infeasible (rayv), -1 gave up
  int solve(){ for(int it=0;it<250;it++){ int r=-1; double w=1e-9; bool low=false; for(int i=0;i<m;i++){ double a=lo[B[i]]-xb[i],b=xb[i]-hi[B[i]]; if(a>w){w=a;r=i;low=true;} if(b>w){w=b;r=i;low=false;} } if(r<0)return 1; double*R=t[r]; int cd[NV],n=0; double ra[NV]; for(int j=0;j<NV;j++){ double al=low?-R[j]:R[j]; if(hi[N[j]]-lo[N[j]]<=1e-13)continue; if((!up[j]&&al>1e-9)||(up[j]&&al<-1e-9)){ ra[j]=fabs(d[j])/fabs(R[j]); cd[n++]=j; } }
      double sl=w; int q=-1; while(n){ int b=0; for(int k=1;k<n;k++) if(ra[cd[k]]<ra[cd[b]]-1e-13||(ra[cd[k]]<ra[cd[b]]+1e-13&&fabs(R[cd[k]])>fabs(R[cd[b]]))) b=k; int j=cd[b]; double g=fabs(R[j])*(hi[N[j]]-lo[N[j]]); if(sl-g>1e-12&&n>=1){ sl-=g; flip(j); cd[b]=cd[--n]; if(n==0){ q=-2; } continue; } q=j; break; }
      if(q<0){ for(int i=0;i<m;i++)rayv[i]=0; for(int j=0;j<NV;j++) if(N[j]>=NV)rayv[N[j]-NV]=R[j]; if(B[r]>=NV)rayv[B[r]-NV]=1; return 0; }
      double p=R[q],tg=low?lo[B[r]]:hi[B[r]],dx=(xb[r]-tg)/p; double xq=xn[q]+dx; double col[MR]; for(int i=0;i<m;i++)col[i]=t[i][q]; for(int i=0;i<m;i++)xb[i]-=col[i]*dx; double ip=1/p; for(int j=0;j<NV;j++)R[j]*=ip; R[q]=ip; for(int i=0;i<m;i++) if(i!=r&&col[i]!=0){ double c=col[i]; double*Ti=t[i]; Ti[q]=0; for(int j=0;j<NV;j++)Ti[j]-=c*R[j]; } double dq=d[q]; d[q]=0; for(int j=0;j<NV;j++)d[j]-=dq*R[j]; int o=B[r]; B[r]=N[q]; xb[r]=xq; N[q]=o; xn[q]=tg; up[q]=!low; }
    return -1; }
  void get(double*x,vector<double>&y){ for(int j=0;j<NV;j++)if(N[j]<NV)x[N[j]]=xn[j]; for(int i=0;i<m;i++)if(B[i]<NV)x[B[i]]=xb[i]; y.assign(m,0); for(int j=0;j<NV;j++)if(N[j]>=NV)y[N[j]-NV]=-d[j]; }
};
typedef Lp Highs; static atomic<long> FAIL{0};
struct Cut{ int type,a,b,c; V3 w1,w2; };       // type 0 wall (body,axis,side,w1); 1 pair (pair,ki,kj,w1,w2)
struct Cell{ double v[NC]; int nb,dep; double wt; vector<Cut> cu; };
struct Row{ double a[NV],b; int kind,id; double e[4]; Cut c; };
struct Node{
  const Cell&C; int NB; M3 R[2]; double rho[2]; V3 um[2],N[3],E[3]; vector<Row> rows; double sl[3],c0,lb[NV],ub[NV],x[NV],viol; vector<double> y; Highs&h; long nl=0;
  Node(const Cell&c,Highs&H):C(c),NB(c.nb),h(H){
    const double*v=C.v; for(int i=0;i<2;i++){ const double*q=v+6+6*i,*e=q+3; R[i]=rotq(q[0],q[1],q[2]); rho[i]=0; um[i]={0,0,0}; V3 Q={q[0],q[1],q[2]};
      for(int k=0;k<8;k++){ V3 p={q[0]+(k&1?e[0]:-e[0]),q[1]+(k&2?e[1]:-e[1]),q[2]+(k&4?e[2]:-e[2])}; double s=1+dot(Q,p); if(s<=1e-9){rho[i]=1e3; um[i]={1e3,1e3,1e3}; break;} V3 z=cr(Q,p),u={(p[0]-Q[0]-z[0])/s,(p[1]-Q[1]-z[1])/s,(p[2]-Q[2]-z[2])/s}; rho[i]=max(rho[i],nrm(u)*(1+1e-12)); for(int m=0;m<3;m++)um[i][m]=max(um[i][m],fabs(u[m])*(1+1e-12)); } }
    for(int p=0;p<3;p++){ const double*o=v+18+7*p; int k=(int)o[0]; N[p]={0,0,0};E[p]={0,0,0}; N[p][k]=o[1]; N[p][(k+1)%3]=o[2]; N[p][(k+2)%3]=o[3]; E[p][(k+1)%3]=o[4]; E[p][(k+2)%3]=o[5]; }
    // rotation cells in the variable u
    for(int i=0;i<2;i++) for(int k=0;k<3;k++) for(int g=1;g>=-1;g-=2){ Row r=blank(); const double*q=v+6+6*i; double t=q[k]+g*q[3+k]; int o=12+3*i; r.a[o+k]+=g; r.a[o+(k+2)%3]+=g*q[(k+1)%3]; r.a[o+(k+1)%3]-=g*q[(k+2)%3]; r.b=-g*(q[k]-t); for(int m=0;m<3;m++) r.a[o+m]+=g*t*q[m]; push(r); }
    simple(1,1,0,-1,0); simple(2,1,1,-1,0); for(int k=0;k<3;k++) simple(3+k,1,k,-.5,0); for(int i=0;i<NB;i++)for(int k=0;k<3;k++) simple(3+3*i+k,1,k,-1,-AM[i]);
    c0=0; for(int k=0;k<3;k++){ double l=v[k],u=v[3+k]; if(u-l>1e-9){ sl[k]=(log(u)-log(l))/(u-l); c0+=min(log(u)-sl[k]*u,log(l)-sl[k]*l); } else { sl[k]=0; c0+=log(l); } }
    for(int p=0;p<(NB==3?3:1);p++) for(int k=0;k<3;k++){ int o=39+3*p+k,a=3+3*PI_[p][0]+k,b=3+3*PI_[p][1]+k; simple(a,1,b,-1,v[o+9]); simple(a,-1,b,1,-v[o]); }
    for(auto&c:C.cu) if(NB==3||c.type==0||c.a==0) cut(c,false);
    for(int i=0;i<2;i++)for(int k=0;k<3;k++){ V3 w=supp(i,R[i].row(k)); wall(i,k,0,w,false); wall(i,k,1,w,false); }
    for(int p=0;p<(NB==3?3:1);p++) pc(p,N[p],R,false);
    for(int k=0;k<3;k++){ lb[k]=v[k];ub[k]=v[3+k]; for(int i=0;i<3;i++){lb[3+3*i+k]=AM[i];ub[3+3*i+k]=v[3+k]-AM[i];} for(int i=0;i<2;i++){lb[12+3*i+k]=-um[i][k];ub[12+3*i+k]=um[i][k];} } for(int p=0;p<3;p++)for(int t=0;t<2;t++){ub[18+2*p+t]=v[18+7*p+4+t];lb[18+2*p+t]=-ub[18+2*p+t];}
    h.init(lb,ub); for(auto&r:rows)h.add(r.a,r.b); }
  bool empty(){ for(int j=0;j<NV;j++) if((NB==3||!((j>=9&&j<12)||j>=20))&&ub[j]<lb[j]-1e-9) return true; return false; }
  Row blank(){ Row r; memset(r.a,0,sizeof r.a); r.b=0; r.kind=-1; r.id=0; memset(r.e,0,sizeof r.e); return r; }
  void push(Row&r){ r.b+=1e-10; rows.push_back(r); }
  void simple(int i,double a,int j,double b,double c){ Row r=blank(); r.a[i]=a; r.a[j]+=b; r.b=c; push(r); }
  void live(){ h.add(rows.back().a,rows.back().b); }
  void wall(int i,int k,int side,const V3&w,bool lv){ Row r=blank(); V3 d=R[i].row(k),g=cr(w,d); double e=err(d,w,rho[i]); r.a[3+3*i+k]=side?1:-1; if(side)r.a[k]=-1; for(int m=0;m<3;m++) r.a[12+3*i+m]=2*g[m]; r.b=-dot(d,w)+e; r.kind=0; r.id=i; r.e[0]=e; r.c={0,i,k,side,w,w}; push(r); if(lv)live(); }
  void pairrow(Row&r,int p,const V3&w1,const V3&w2,int ki,int kj){ int i=PI_[p][0],j=PI_[p][1]; const V3&n0=N[p]; const double*lo=C.v+39+3*p,*hi=lo+9; V3 mid,hw; for(int k=0;k<3;k++){mid[k]=.5*(lo[k]+hi[k]);hw[k]=.5*(hi[k]-lo[k]);r.a[3+3*i+k]-=n0[k];r.a[3+3*j+k]+=n0[k];}
    for(int q=0;q<2;q++){ const V3&w=q?w2:w1; int bd=q?kj:ki; if(bd<0){ r.b-=dot(n0,w); for(int k=0;k<3;k++)mid[k]-=w[k]; continue; }
      V3 d=R[bd].tm(n0),g=cr(w,d); double e=err(d,w,rho[bd]); r.b+=-dot(d,w)+e; r.e[bd]+=e; for(int k=0;k<3;k++) r.a[12+3*bd+k]+=2*g[k];
      for(int k=0;k<3;k++) if(E[p][k]>0){ V3 dk=R[bd].row(k),gk=cr(w,dk),md={-dk[0],-dk[1],-dk[2]}; mid[k]-=dot(dk,w); hw[k]+=2*(fabs(gk[0])*um[bd][0]+fabs(gk[1])*um[bd][1]+fabs(gk[2])*um[bd][2])+max(err(dk,w,rho[bd]),err(md,w,rho[bd])); } }
    int ax=(int)C.v[18+7*p]; for(int t=0;t<2;t++){ int k=(ax+1+t)%3; r.a[18+2*p+t]=-mid[k]; double e=E[p][k]*hw[k]; r.b+=e; r.e[2+t]=e; } }
  void pair(int p,const V3&w1,const V3&w2,int ki,int kj,bool lv){ Row r=blank(); pairrow(r,p,w1,w2,ki,kj); r.kind=1; r.id=p; r.c={1,p,ki,kj,w1,w2}; push(r); if(lv)live(); }
  void cut(const Cut&c,bool lv){ if(c.type==0) wall(c.a,c.b,c.c,c.w1,lv); else pair(c.a,c.w1,c.w2,c.b,c.c,lv); }
  V3 uv(const V3&n){ double s=nrm(n); return {n[0]/s,n[1]/s,n[2]/s}; }
  void pc(int p,const V3&n,const M3*Q,bool lv){ int i=PI_[p][0],j=PI_[p][1]; V3 m=uv(n),a,b; for(int k=0;k<3;k++){a[k]=AM[i]*m[k];b[k]=AM[j]*m[k];} pair(p,a,b,-1,-1,lv); V3 wi=supp(i,Q[i].tm(n)); if(j==2) pair(p,wi,b,i,-1,lv); else pair(p,wi,supp(j,Q[j].tm(n)),i,j,lv); }
  // lower bound of min c.x from row multipliers d (<=0), valid whatever the solver did
  double safe(const double*c,const vector<double>&d,double scale=1){ double z[NV],s=0; for(int j=0;j<NV;j++)z[j]=c?c[j]:0; for(size_t i=0;i<rows.size();i++){ double q=min(0.,d[i]*scale); if(q==0)continue; s+=q*rows[i].b; for(int j=0;j<NV;j++) z[j]-=q*rows[i].a[j]; } for(int j=0;j<NV;j++) s+=min(z[j]*lb[j],z[j]*max(lb[j],ub[j])); return s; }
  bool ray(){ vector<double> r(h.rayv,h.rayv+rows.size()); double m=0; for(double q:r)m=max(m,fabs(q)); if(m==0)return false; return safe(nullptr,r,1/m)>1e-9||safe(nullptr,r,-1/m)>1e-9; }
  // 1 optimal, 0 proved infeasible, -1 no result
  int run(const double*c,double&bd){ if(rows.size()>Lp::MR-8)return -1; h.cost(c); int st=h.solve(); nl++; if(st==1){ h.get(x,y); bd=safe(c,y); return 1; } if(st==0&&ray()) return 0; FAIL++; return -1; }
  M3 rel(const double*u){ double s=1/(1+u[0]*u[0]+u[1]*u[1]+u[2]*u[2]); M3 X={{{0,-u[2],u[1]},{u[2],0,-u[0]},{-u[1],u[0],0}}},X2=mul(X,X),r; for(int i=0;i<3;i++)for(int j=0;j<3;j++) r.m[i][j]=(i==j)+2*s*(X.m[i][j]+X2.m[i][j]); return r; }
  int separate(double tol,double*g){ // adds violated rows (g==0) or charges the violation to the errors
    M3 Q[2]; for(int i=0;i<2;i++) Q[i]=mul(R[i],rel(x+12+3*i)); int n=0; static const double W=getenv("TRIW")?atof(getenv("TRIW")):.03; viol=0;
    for(int i=0;i<2;i++)for(int k=0;k<3;k++){ V3 d=Q[i].row(k),w=supp(i,d); double hk=dot(d,w),c=x[3+3*i+k]; if(!g){ if(c<hk-tol){wall(i,k,0,w,true);n++;} if(c>x[k]-hk+tol){wall(i,k,1,w,true);n++;} } else { double v=max(0.,hk-c)+max(0.,c-x[k]+hk); viol+=v; g[3+i]+=W*.3*v; } }
    for(int p=0;p<(NB==3?3:1);p++){ int i=PI_[p][0],j=PI_[p][1],ax=(int)C.v[18+7*p]; V3 v=N[p]; v[(ax+1)%3]+=x[18+2*p]; v[(ax+2)%3]+=x[19+2*p]; double D=0; for(int k=0;k<3;k++)D+=v[k]*(x[3+3*i+k]-x[3+3*j+k]); auto S=[&](int t){ if(t==2)return RB*nrm(v); V3 q=Q[t].tm(v); return sqrt(A2[t][0]*q[0]*q[0]+A2[t][1]*q[1]*q[1]+A2[t][2]*q[2]*q[2]); }; double vi=S(i)+S(j)-D; if(!g){ if(vi>tol){pc(p,v,Q,true);n++;} continue; } if(vi<=0)continue;
      viol+=vi; Row r=blank(); V3 m=uv(v),b={RB*m[0],RB*m[1],RB*m[2]}; pairrow(r,p,supp(i,Q[i].tm(v)),j==2?b:supp(j,Q[j].tm(v)),i,j==2?-1:j); double s=max(1e-12,r.e[0]+r.e[1]+r.e[2]+r.e[3]); g[3]+=.3*W*vi*r.e[0]/s; g[4]+=.3*W*vi*r.e[1]/s; g[5+2*p]+=.6*W*vi*r.e[2]/s; g[6+2*p]+=.6*W*vi*r.e[3]/s; }
    return n; }
  void score(double*g){ for(int k=0;k<11;k++)g[k]=0; for(int k=0;k<3;k++) if(C.v[3+k]-C.v[k]>1e-9) g[k]=.7*max(0.,log(max(1e-9,x[k]))-sl[k]*x[k]-(log(C.v[3+k])-sl[k]*C.v[3+k])); for(size_t i=0;i<rows.size()&&i<y.size();i++){ double q=fabs(y[i]); auto&r=rows[i]; if(r.kind<0||q<1e-12)continue; if(r.kind==0) g[3+r.id]+=.3*q*r.e[0]; else { g[3]+=.3*q*r.e[0]; g[4]+=.3*q*r.e[1]; g[5+2*r.id]+=.6*q*r.e[2]; g[6+2*r.id]+=.6*q*r.e[3]; } } separate(0,g); }
  bool tighten(Cell&D){ // ranges of sides and centre differences under volume <= T ; false: nothing left
    Row r=blank(); for(int k=0;k<3;k++)r.a[k]=sl[k]; r.b=LT-c0; push(r); live(); double c[NV]; auto one=[&](int a,int b,int lo,int hi){ for(int sg=1;sg>=-1;sg-=2){ for(int j=0;j<NV;j++)c[j]=0; c[a]=sg; if(b>=0)c[b]=-sg; double v; int s=run(c,v); if(s==0)return false; if(s<0)continue; if(sg>0)D.v[lo]=max(D.v[lo],v-1e-9); else D.v[hi]=min(D.v[hi],-v+1e-9); } return D.v[lo]<=D.v[hi]; };
    for(int k=0;k<3;k++) if(!one(k,-1,k,3+k))return false; for(int p=0;p<(NB==3?3:1);p++)for(int k=0;k<3;k++) if(!one(3+3*PI_[p][0]+k,3+3*PI_[p][1]+k,39+3*p+k,48+3*p+k)) return false; return true; }
};
// 0 excluded, 1 open (D: tightened cell with cuts, g scores, tv violation)
static int process(const Cell&c,Cell&D,double*g,double&tv,Highs&h,long&nl){ Node N(c,h); if(N.empty())return 0; double cost[NV]={0},v; for(int k=0;k<3;k++)cost[k]=N.sl[k]; int st=1; bool ok=false;
  for(int r=0;r<6;r++){ st=N.run(cost,v); if(st==0||(st==1&&v+N.c0>LT+1e-9)){nl+=N.nl;return 0;} if(st<0)break; ok=true; if(N.separate(r<3?2e-3:5e-4,nullptr)==0)break; ok=false; } if(!ok&&st==1){ st=N.run(cost,v); if(st==0||(st==1&&v+N.c0>LT+1e-9)){nl+=N.nl;return 0;} }
  D=c; D.cu.clear(); if(st<0){ for(int k=0;k<11;k++)g[k]=0; tv=9; nl+=N.nl; return 1; } N.score(g); tv=N.viol; for(size_t i=0;i<N.rows.size()&&i<N.y.size();i++) if(N.rows[i].kind>=0&&fabs(N.y[i])>1e-9) D.cu.push_back(N.rows[i].c); bool k=N.tighten(D); nl+=N.nl; return k; }
static void branch(const Cell&c,const double*g0,Cell&a,Cell&b){ double g[11]; copy(g0,g0+11,g); if(c.nb==2) for(int j=7;j<11;j++)g[j]=0; const double*v=c.v; if(*max_element(g,g+11)<=1e-9){ g[3]=max({v[9],v[10],v[11]}); g[4]=max({v[15],v[16],v[17]}); for(int p=0;p<(c.nb==3?3:1);p++)for(int t=0;t<2;t++)g[5+2*p+t]=v[18+7*p+4+t]; }
  int j=max_element(g,g+11)-g; a=c;b=c; a.dep=b.dep=c.dep+1; a.wt=b.wt=2*c.wt; if(j<3){ double m=.5*(v[j]+v[3+j]); a.v[3+j]=m; b.v[j]=m; return; } int cc,e; if(j<5){ int o=6+6*(j-3),k=max_element(v+o+3,v+o+6)-(v+o+3); cc=o+k;e=o+3+k; } else { int p=(j-5)/2,t=(j-5)%2; cc=18+7*p+2+t;e=18+7*p+4+t; } double w=.5*v[e]; a.v[cc]-=w;a.v[e]=w;b.v[cc]+=w;b.v[e]=w; }
static void face(Cell&c,int p,int f){ double*o=c.v+18+7*p; o[0]=f/2; o[1]=f%2?-1:1; o[2]=o[3]=0; o[4]=o[5]=1; o[6]=0; for(int k=0;k<3;k++){c.v[39+3*p+k]=-T/4;c.v[48+3*p+k]=T/4;} }
static vector<Cell> enter(const Cell&c){ vector<Cell> r; for(int f=0;f<6;f++)for(int g=0;g<6;g++){ Cell d=c; d.nb=3; d.wt=c.wt*36; face(d,1,f); face(d,2,g); r.push_back(d);} return r; }
static vector<Cell> roots(){ vector<Cell> r; for(int f=0;f<6;f++){ Cell c; memset(c.v,0,sizeof c.v); c.nb=2;c.dep=0;c.wt=6; for(int k=0;k<3;k++){c.v[k]=2;c.v[9+k]=1;c.v[15+k]=1;} c.v[3]=T/4;c.v[4]=min(T/4,sqrt(T/2));c.v[5]=cbrt(T)*(1+1e-12); face(c,0,f);face(c,1,0);face(c,2,0); r.push_back(c);} return r; }
static void opts(Highs&h){}
static void save(const string&f,const vector<Cell>&S,const array<double,6>&st){ string t=f+".tmp"; FILE*o=fopen(t.c_str(),"wb"); double hd[8]={T,TAU,(double)S.size(),st[0],st[1],st[2],st[3],st[4]}; fwrite(hd,8,8,o); for(auto&c:S){ double q[3]={(double)c.nb,(double)c.dep,c.wt}; fwrite(c.v,8,NC,o); fwrite(q,8,3,o);} fclose(o); rename(t.c_str(),f.c_str()); }
int main(int n,char**a){ string md=a[1];
  if(md=="probe"){ T=atof(a[2]);LT=log(T);TAU=atof(a[3]); ifstream f(a[4]); double z; vector<double> d; while(f>>z)d.push_back(z); auto hp=make_unique<Highs>(); Highs&h=*hp; long nl=0; int np=d.size()/22; // per packing: L3 q1 3 q2 3 then per pair face,n1,n2 (3x3), c 0..3 unused
    for(int i=0;i<np;i++){ double*q=&d[22*i]; int B=(int)q[21]; auto in=[&](const Cell&c){ for(int k=0;k<3;k++) if(q[k]<c.v[k]-1e-7||q[k]>c.v[3+k]+1e-7||fabs(q[3+k]-c.v[6+k])>c.v[9+k]+1e-7||fabs(q[6+k]-c.v[12+k])>c.v[15+k]+1e-7)return false; for(int p=0;p<(c.nb==3?3:1);p++){ const double*o=c.v+18+7*p; int fc=(int)q[9+3*p]; if(fc!=2*(int)o[0]+(o[1]<0))return false; for(int t=0;t<2;t++) if(fabs(q[10+3*p+t]-o[2+t])>o[4+t]+1e-7)return false; } return true; };
      vector<Cell> S=roots(); Cell c; bool ok=true; int dep=0,sw=-1; for(auto&r:S)if(in(r))c=r; double g[11],tv; while(dep<70){ Cell D; if(!process(c,D,g,tv,h,nl)){ok=false;break;} vector<Cell> K; if(D.nb==2&&tv<TAU&&B==3){K=enter(D);sw=dep;} else { K.resize(2); branch(D,g,K[0],K[1]); } bool fd=false; for(auto&k:K) if(in(k)){c=k;fd=true;break;} if(!fd){puts("packing lost in a cut");ok=false;break;} dep++; if(n>6&&dep==atoi(a[5])){ save(a[6],{c},{}); printf("cell at depth %d saved, bodies %d, share 1/%.3g\n",dep,c.nb,c.wt); return 0; } }
      printf("packing %d volume %.4f bodies %d followed to depth %d ball entered at %d %s\n",i,q[0]*q[1]*q[2],B,dep,sw,ok?"kept":"EXCLUDED: ERROR"); } return 0; }
  T=atof(a[2]);LT=log(T);TAU=atof(a[3]);
  if(md=="dive"){ int nt=atoi(a[4]); double TL=atof(a[5]); mutex m; vector<double> es; double two=0,ent=0; atomic<long> cells{0}; vector<thread> th; auto t0=chrono::steady_clock::now(); auto el=[&]{return chrono::duration<double>(chrono::steady_clock::now()-t0).count();};
    for(int t=0;t<nt;t++) th.emplace_back([&,t]{ mt19937_64 r(100+t); auto hp=make_unique<Highs>(); Highs&h=*hp; long nl=0; auto Rt=roots(); while(el()<TL){ Cell c=Rt[r()%6]; double tot=0,t2=0,e=0; while(true){ tot+=c.wt; if(c.nb==2)t2+=c.wt; cells++; Cell D; double g[11],tv; if(!process(c,D,g,tv,h,nl)||c.dep>90)break; if(D.nb==2&&tv<TAU){ e+=c.wt; auto K=enter(D); c=K[r()%36]; continue; } Cell A,B; branch(D,g,A,B); c=r()&1?A:B; } lock_guard<mutex> l(m); es.push_back(tot);two+=t2;ent+=e; } }); for(auto&x:th)x.join(); double s=0,s2=0,mx=0; for(double e:es){s+=e;s2+=e*e;mx=max(mx,e);} int k=es.size(); printf("T %g tau %g dives %d cells %.2e +- %.1e two-body %.2e ball enters %.1e largest share %.2f speed %.0f cells/s, lps without result %ld\n",T,TAU,k,s/k,sqrt(s2/k-s*s/k/k)/sqrt(k),two/k,ent/k,mx/s,cells/el(),FAIL.load()); return 0; }
  string sf=a[4]; int nt=atoi(a[5]); double TL=atof(a[6]); vector<Cell> S; array<double,6> st{}; // nodes,lps,cpu,closed fraction,nb3 nodes
  if(FILE*f=fopen(sf.c_str(),"rb")){ double hd[8]; if(fread(hd,8,8,f)!=8)return 1; if(hd[0]!=T){puts("state has another target");return 1;} for(int i=0;i<5;i++)st[i]=hd[3+i]; long k=(long)hd[2]; for(long i=0;i<k;i++){ Cell c; double q[3]; if(fread(c.v,8,NC,f)!=NC||fread(q,8,3,f)!=3)return 1; c.nb=q[0];c.dep=q[1];c.wt=q[2];S.push_back(c);} fclose(f);} else S=roots();
  mutex m; vector<Cell> cur(nt); vector<char> busy(nt,0); atomic<bool> stop{false}; auto t0=chrono::steady_clock::now(); auto el=[&]{return chrono::duration<double>(chrono::steady_clock::now()-t0).count();}; vector<thread> th;
  for(int t=0;t<nt;t++) th.emplace_back([&,t]{ auto hp=make_unique<Highs>(); Highs&h=*hp; while(!stop){ { lock_guard<mutex> l(m); if(S.empty()){ if(!count(busy.begin(),busy.end(),1))return; } else { cur[t]=S.back();S.pop_back();busy[t]=1; } } if(!busy[t]){this_thread::sleep_for(chrono::milliseconds(20));continue;}
      vector<Cell> L{cur[t]}; long k=0,k3=0,nl=0; double cl=0,b0=el(); while(!L.empty()&&k<1500){ Cell c=move(L.back());L.pop_back(); k++; k3+=c.nb==3; Cell D; double g[11],tv; if(!process(c,D,g,tv,h,nl)){cl+=1/c.wt;continue;} if(c.dep>200){puts("too deep");exit(1);} if(D.nb==2&&tv<TAU){ for(auto&x:enter(D))L.push_back(x); } else { Cell A,B; branch(D,g,A,B); L.push_back(A);L.push_back(B);} }
      lock_guard<mutex> l(m); if(S.size()<(size_t)nt*4) S.insert(S.begin(),L.begin(),L.end()); else S.insert(S.end(),L.begin(),L.end()); busy[t]=0; st[0]+=k;st[1]+=nl;st[2]+=el()-b0;st[3]+=cl;st[4]+=k3; } });
  double ls=0,lp=0; while(true){ this_thread::sleep_for(chrono::milliseconds(200)); double e=el(); bool end; { lock_guard<mutex> l(m); end=S.empty()&&!count(busy.begin(),busy.end(),1); vector<Cell> A; if(e-ls>120||e>TL||end){ A=S; for(int t=0;t<nt;t++)if(busy[t])A.push_back(cur[t]); save(sf,A,st); ls=e; } if(e-lp>30||e>TL||end){ lp=e; printf("T %g cells %.4g (with ball %.3g) lps %.3g open %zu closed %.6f cpu %.0f %.0fs\n",T,st[0],st[4],st[1],S.size(),st[3],st[2],e); fflush(stdout);} } if(end){ stop=true; for(auto&x:th)x.join(); printf("END PROVED volume > %.6g : 0 cells open\n",T); return 0; } if(e>TL){ stop=true; break; } }
  for(auto&x:th)x.join(); save(sf,S,st); printf("END not complete, %zu open, closed %.6f cells %.4g\n",S.size(),st[3],st[0]); }
