// pbb3 (pbb2 with necessary conditions for a minimiser): proves  min sum_e w_e tanh((p_i+n_j)/2) >= target  over p in [0,1]^20, n in [-1,0]^20 by branch and bound over real boxes.
// usage: pbb2 file target seconds part parts [verbose]
// Box: every variable has an interval [lo,hi] (integers, unit 1/FN) and a grid of at most 17 points with spacing st inside it, both ends included. Children share the split point, so they cover the box.
// Table: C(a,b) = w tanh(z/2) - (hp^2+hn^2)/8 * K, K >= (w f'')^+ on [z-hp-hn, z+hp+hn].  For a real point x of the box round every variable independently to a grid neighbour with mean x:
//   E w f(z^) <= w f(z) + K/2 Var(z^), Var <= (hp^2+hn^2)/4, hence E C(rounded) <= w f(z) and min over grid of the sum of C <= the true minimum on the box.
// Bound of a grid problem: with g_s <= 1/nf_s and any backward messages B, one pass gives  sum C >= sum_s (1-nf_s g_s) min theta_s.  Single precision; EPS covers its rounding.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>
#include <random>
using namespace std; typedef float real; const int N=40,MG=18,FN=256; const double EPS=1e-5; int ME; double w[100]; int ei[100],ej[100]; int ordr[N],pos_[N]; struct Ar{int e,o;}; vector<Ar> fw[N],bw[N]; double gam[N];
static double FT[2*FN+1],F2[2*FN+1];     // f and |f''| at z=(k-FN)/FN
struct Node{ short lo[N],hi[N],st[N],n[N]; double b; int dep; long id; real M[80][2][MG]; real T[80][2][MG][MG]; };
static bool sw[100];
void table(Node&q,int e){ int a=ei[e],b=ej[e]; double hp=double(q.st[a])/FN,hn=double(q.st[b])/FN,co=(hp*hp+hn*hn)/8; int R=q.st[a]+q.st[b];
  for(int x=0;x<q.n[a];x++)for(int y=0;y<q.n[b];y++){ int k=q.lo[a]+x*q.st[a]+q.lo[b]+y*q.st[b]; int l=max(0,k-R),u=min(2*FN,k+R); double K; // k index of z; w>0 needs max f'' (z<0 side: f''>0), w<0 max of -f''. |f''| grows with |z| on [-1,1]
      if(w[e]>0)K=l<FN?w[e]*F2[l]:0; else K=u>FN?-w[e]*F2[u]:0; real C=w[e]*FT[k]-co*K; if(sw[e]){q.T[e][0][y][x]=C;q.T[e][1][x][y]=C;}else{q.T[e][0][x][y]=C;q.T[e][1][y][x]=C;} } }
double pass(Node&q,bool fwd,real(*th)[MG]=0){ double LB=0; real t[MG],s[MG],r[MG];
  for(int k=0;k<N;k++){ int v=ordr[fwd?k:N-1-k],m=q.n[v]; for(int a=0;a<m;a++)t[a]=0; for(auto&A:fw[v]){real*u=q.M[A.e][1];for(int a=0;a<m;a++)t[a]+=u[a];} for(auto&A:bw[v]){real*u=q.M[A.e][0];for(int a=0;a<m;a++)t[a]+=u[a];}
    auto&out=fwd?fw[v]:bw[v]; real mn=1e9f; for(int a=0;a<m;a++)mn=min(mn,t[a]); double g=gam[v]; LB+=(1-g*out.size())*mn; if(th)memcpy(th[v],t,sizeof(t));
    for(auto&A:out){ real*in=q.M[A.e][fwd?1:0],*ou=q.M[A.e][fwd?0:1]; for(int a=0;a<m;a++)s[a]=(real)g*t[a]-in[a]; for(int b=0;b<MG;b++)r[b]=1e9f; for(int a=0;a<m;a++){real x=s[a];real*row=q.T[A.e][fwd?0:1][a];for(int b=0;b<MG;b++){real y=x+row[b];r[b]=y<r[b]?y:r[b];}} for(int b=0;b<q.n[A.o];b++)ou[b]=r[b]; } } return LB; }
double solve(Node&q,int it,double target){ double b=q.b; for(int k=0;k<it;k++){ double c=max(pass(q,true),pass(q,false)); if(c>=target)return c; if(k>3&&c<b+(target-b)*.001){b=max(b,c);break;} b=max(b,c);} return b; }
void setdom(Node&q,int v,int L,int H){ // new interval; refine the grid when few points are left; messages interpolated
  int os=q.st[v],ol=q.lo[v]; int s=os; while((H-L)/s<8&&s>1)s/=2; int m=(H-L)/s+1; auto ip=[&](real*M){real o[MG];memcpy(o,M,sizeof(o));int on=q.n[v];for(int a=0;a<m;a++){double x=double(L+a*s-ol)/os;int i=min((int)x,on-2);double f=x-i;M[a]=(1-f)*o[i]+f*o[i+1];}};
  for(auto&A:fw[v])ip(q.M[A.e][1]); for(auto&A:bw[v])ip(q.M[A.e][0]); q.lo[v]=L;q.hi[v]=H;q.st[v]=s;q.n[v]=m; for(int e=0;e<ME;e++)if(ei[e]==v||ej[e]==v)table(q,e); }
// Necessary conditions at a global minimiser x* of the whole domain (it exists, the domain is compact), one variable at a time: slope >= 0 if x*_v is above 0, slope <= 0 if below FN, second derivative >= 0 if strictly inside.
// A box where they fail for a variable does not hold x* and is dropped, or the variable is fixed to the end of the domain. Slope = sum w h(z), h=(1-t^2)/2 falls with |z|; f''=-t(1-t^2)/2 falls with z on [-1,1].
static double HT[2*FN+1],S2[2*FN+1]; static long nd=0,nf=0;
bool reduce_(Node&q){ bool ch=true; while(ch){ ch=false; for(int v=0;v<N;v++){ if(q.lo[v]==q.hi[v]&&(q.lo[v]==0||q.lo[v]==FN))continue; double gl=0,gh=0,cl=0,chh=0;
    for(int e=0;e<ME;e++)if(ei[e]==v||ej[e]==v){ int l=q.lo[ei[e]]+q.lo[ej[e]],u=q.hi[ei[e]]+q.hi[ej[e]]; double hmax=(l<=FN&&u>=FN)?.5:max(HT[l],HT[u]),hmin=min(HT[l],HT[u]),W=w[e]; if(W>0){gl+=W*hmin;gh+=W*hmax;cl+=W*S2[u];chh+=W*S2[l];}else{gl+=W*hmax;gh+=W*hmin;cl+=W*S2[l];chh+=W*S2[u];} }
    int to=-1; if(gl>1e-9)to=0; else if(gh<-1e-9)to=FN; else if(chh<-1e-9){ if(q.lo[v]>0&&q.hi[v]<FN){nd++;return false;} if(q.lo[v]>0)to=FN; else if(q.hi[v]<FN)to=0; }
    if(to<0)continue; if(to<q.lo[v]||to>q.hi[v]){nd++;return false;} if(q.lo[v]!=q.hi[v]){setdom(q,v,to,to);nf++;ch=true;} } } return true; }
// local descent from a start inside the domain (double precision); used only to find points below the target
double local(double*x,int it){ double g[N],xo[N],go[N],st=2,best=1e9,bx[N]; for(int k=0;k<it;k++){ double v=0; for(int i=0;i<N;i++)g[i]=0; for(int e=0;e<ME;e++){double s=tanh(.5*(x[ei[e]]+x[ej[e]]));v+=w[e]*s;double d=w[e]*.5*(1-s*s);g[ei[e]]+=d;g[ej[e]]+=d;}
    if(v<best){best=v;memcpy(bx,x,sizeof(bx));} if(k){double a=0,b=0;for(int i=0;i<N;i++){double dx=x[i]-xo[i],dg=g[i]-go[i];a+=dx*dx;b+=dx*dg;} if(a<1e-20)break; st=b>1e-16?min(max(a/b,1e-2),1e3):1e3;}
    memcpy(xo,x,sizeof(xo));memcpy(go,g,sizeof(go)); for(int i=0;i<N;i++){double l=i<20?0:-1;x[i]=min(max(x[i]-st*g[i],l),l+1);} } memcpy(x,bx,sizeof(bx)); return best; }
int main(int c,char**v){ FILE*f=fopen(v[1],"r"); double target=atof(v[2])+EPS,TL=atof(v[3]); int part=atoi(v[4]),parts=atoi(v[5]); if(fscanf(f,"%d",&ME)!=1)return 1; for(int e=0;e<ME;e++){if(fscanf(f,"%d %d %lf",ei+e,ej+e,w+e)!=3)return 1; ej[e]+=20;}
  for(int k=0;k<=2*FN;k++){double z=double(k-FN)/FN,t=tanh(z/2);FT[k]=t;F2[k]=fabs(.5*t*(1-t*t))*(1+1e-9);HT[k]=(1-t*t)/2;S2[k]=-.5*t*(1-t*t);}
  mt19937 R(1); int bs=1e9; vector<int> o(N),bo; for(int i=0;i<N;i++)o[i]=i; auto cost=[&](vector<int>&o){int p[N];for(int i=0;i<N;i++)p[o[i]]=i;int F[N]={0},B[N]={0};for(int e=0;e<ME;e++){int a=ei[e],b=ej[e];if(p[a]>p[b])swap(a,b);F[a]++;B[b]++;}int s=0;for(int i=0;i<N;i++)s+=max(F[i],B[i]);return s;};
  for(int r=0;r<30;r++){shuffle(o.begin(),o.end(),R);int s=cost(o);for(int k=0;k<20000;k++){int a=R()%N,b=R()%N;swap(o[a],o[b]);int z=cost(o);if(z<=s)s=z;else swap(o[a],o[b]);}if(s<bs){bs=s;bo=o;}}
  for(int i=0;i<N;i++){ordr[i]=bo[i];pos_[bo[i]]=i;} for(int e=0;e<ME;e++){int a=ei[e],b=ej[e];sw[e]=pos_[a]>pos_[b];int A=sw[e]?b:a,B=sw[e]?a:b;fw[A].push_back({e,B});bw[B].push_back({e,A});} for(int i=0;i<N;i++)gam[i]=1./max(fw[i].size(),bw[i].size());
  auto t0=chrono::steady_clock::now(); auto el=[&]{return chrono::duration<double>(chrono::steady_clock::now()-t0).count();}; vector<Node*> st,fr; auto nw=[&]{if(fr.size()){Node*x=fr.back();fr.pop_back();return x;}return new Node();}; Node*q=nw(); memset((void*)q,0,sizeof(Node)); for(int i=0;i<N;i++){q->lo[i]=0;q->hi[i]=FN;q->st[i]=FN/16;q->n[i]=17;} for(int e=0;e<ME;e++)table(*q,e); q->b=-1e9;
  for(int k=0;k<600;k++)q->b=max(q->b,max(pass(*q,true),pass(*q,false))); if(part==0)printf("root %.6f target %.6f %.1fs\n",q->b,target-EPS,el()); fflush(stdout); st.push_back(q); long nn=0,id=0; double done=0,tp=0; real th[N][MG]; const int LV=7; 
  while(st.size()){ if(el()>TL){double worst=1e9;for(auto z:st)worst=min(worst,z->b);printf("TIME part %d nodes %ld open %zu share %.5f open worst %.6f\n",part,nn,st.size(),done,worst);return 0;}
    q=st.back();st.pop_back();nn++; if(!reduce_(*q)){done+=pow(.5,q->dep);fr.push_back(q);continue;} double b=solve(*q,100,target);q->b=b; if(b>=target){done+=pow(.5,q->dep);fr.push_back(q);continue;} if(q->dep==LV&&parts>1&&(id++)%parts!=part){done+=pow(.5,LV);fr.push_back(q);continue;}
    pass(*q,true,th); if(nn%4==1){double x[N];for(int i=0;i<N;i++){int a=0;for(int z=0;z<q->n[i];z++)if(th[i][z]<th[i][a])a=z;x[i]=double(q->lo[i]+a*q->st[i])/FN-(i<20?0:1);} double V=local(x,200); if(V<target-EPS){printf("BELOW %.12f nodes %ld %.1fs\n",V,nn,el());for(int i=0;i<N;i++)printf("%.17g ",x[i]);printf("\n");return 0;}} vector<pair<double,pair<int,int>>> K; for(int i=0;i<N;i++){int n=q->n[i];if(n<3)continue;int a=0;for(int x=0;x<n;x++)if(th[i][x]<th[i][a])a=x;double bd=1e9;int bm=-1,mid=n/2;for(int m:{mid,min(max(a,1),n-2),min(max(a+1,1),n-2),min(max(a-1,1),n-2)}){double A=1e9,B=1e9;for(int x=0;x<=m;x++)A=min(A,(double)th[i][x]);for(int x=m;x<n;x++)B=min(B,(double)th[i][x]);double d=fabs(A-B);if(m!=mid)d+=2e-3*(1-double(min(m,n-1-m))/(n-1));if(d<bd){bd=d;bm=m;}}
      K.push_back({(bd+3e-3)/(fw[i].size()+bw[i].size())/pow(double(q->hi[i]-q->lo[i])/FN,1),{i,bm}});}
    if(K.empty()){printf("FAILED: finest box below target %.7f\n",b);return 0;}
    sort(K.begin(),K.end());int nk=min<int>(K.size(),16);double bsco=-1;Node*c0=0,*c1=0; for(int k=0;k<nk;k++){int i=K[k].second.first,m=q->lo[i]+K[k].second.second*q->st[i];Node*z[2];double g[2];for(int s=0;s<2;s++){z[s]=nw();memcpy((void*)z[s],q,sizeof(Node));setdom(*z[s],i,s?m:q->lo[i],s?q->hi[i]:m);double B=b;for(int r=0;r<3;r++){B=max(B,max(pass(*z[s],true),pass(*z[s],false)));if(B>=target)break;}z[s]->b=B;z[s]->dep=q->dep+1;g[s]=min(B,target)-b+1e-7;}
      double sc=g[0]*g[1];if(sc>bsco){if(c0){fr.push_back(c0);fr.push_back(c1);}c0=z[0];c1=z[1];bsco=sc;}else{fr.push_back(z[0]);fr.push_back(z[1]);}}
    fr.push_back(q);if(c0->b<c1->b)swap(c0,c1);st.push_back(c1);st.push_back(c0); if(c>6&&el()-tp>20){tp=el();printf("  part %d nodes %ld open %zu share %.5f %.0fs\n",part,nn,st.size(),done,tp);fflush(stdout);} }
  printf("DONE part %d of %d nodes %ld target %.6f PROVED %.1fs dropped %ld fixed %ld\n",part,parts,nn,target-EPS,el(),nd,nf); }
