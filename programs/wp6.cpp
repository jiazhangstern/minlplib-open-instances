// wp6.cpp: wastepaper6 as two absorbing random walks (fibre, contaminant) on an ordered set of n separators (0 = final reject, n+1 = final accept).
// B&B over start, assignment of separators to positions, orientation, target intervals and x boxes; bounds by monotone value iteration from below.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <thread>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <random>
using namespace std; typedef double D;
static const D al[6]={.29,.13,.06,.15,.2,.17},ga[6]={.74,.79,.71,.8,.7,.85}; static const D T0=log(.1),T1=log(.9); int n; D LOSS=.1,TARGET; atomic<D> UB; mutex mu; 
struct Nd{ unsigned char sm[7],o[7],Al[7],Ah[7],Rl[7],Rh[7]; unsigned char sl,sh; D tl[7],th[7]; };   // o: 1 normal,2 reversed,3 unknown. start interval [sl,sh]
struct BV{D v,u;};
static void pre(const Nd&N,int i,D&cl,D&ch,D&a_l,D&a_h){ cl=1e9;ch=-1;a_l=1e9;a_h=-1; for(int s=0;s<6;s++)if(N.sm[i]>>s&1){ cl=min(cl,exp(ga[s]*N.tl[i]));ch=max(ch,exp(ga[s]*N.th[i]));a_l=min(a_l,exp(al[s]*N.tl[i]));a_h=max(a_h,exp(al[s]*N.th[i]));} }
struct Pc{D cl[7],ch[7],a_l[7],a_h[7];};
static inline D nv(const Nd&N,const Pc&P,const D*V,int i){ D r=1e9; if(N.o[i]&1){ int A=max<int>(N.Al[i],i+1),R=N.Rl[i]; if(R<i&&N.Ah[i]>i) r=P.cl[i]*V[A]+(1-P.cl[i])*V[R]; } if(N.o[i]&2){ int A=N.Al[i],R=max<int>(N.Rl[i],i+1); if(n==6&&N.o[i]==3)A=max(A,1); if(A<i&&N.Rh[i]>i) r=min(r,P.ch[i]*V[A]+(1-P.ch[i])*V[R]); } return r; }
static inline D nu(const Nd&N,const Pc&P,const D*U,int i){ D r=1e9; if(N.o[i]&1){ int A=N.Ah[i],R=min<int>(N.Rh[i],i-1); if(A>i&&N.Rl[i]<i) r=P.a_h[i]*U[A]+(1-P.a_h[i])*U[R]; } if(N.o[i]&2){ int A=min<int>(N.Ah[i],i-1),R=N.Rh[i]; if(n==6&&N.o[i]==3){R=min(R,6);} if(R>i&&N.Al[i]<i) r=min(r,P.a_l[i]*U[A]+(1-P.a_l[i])*U[R]); } return r; }
static BV bnd(const Nd&N,const Pc&P){ D V[8]={0},U[8]={0}; V[n+1]=1;U[0]=1; 
  for(int it=0;it<20000;it++){ D d=0; for(int i=n;i>=1;i--){D x=nv(N,P,V,i); if(x>1.5)return{1e9,1e9}; if(x>V[i]){d=max(d,(x-V[i])/x);V[i]=x;}} for(int i=2;i<=n;i++)if(V[i]<V[i-1])V[i]=V[i-1]; for(int i=1;i<=n;i++){D x=nv(N,P,V,i); if(x>V[i])V[i]=x;} for(int i=2;i<=n;i++)if(V[i]<V[i-1])V[i]=V[i-1]; if(d<1e-7)break; if(V[N.sl]>=TARGET) return {V[N.sl],0}; }
  for(int it=0;it<20000;it++){ D d=0; for(int i=1;i<=n;i++){D x=nu(N,P,U,i); if(x>U[i]){d=max(d,(x-U[i]));U[i]=x;}} for(int i=n-1;i>=1;i--)if(U[i]<U[i+1])U[i]=U[i+1]; for(int i=n;i>=1;i--){D x=nu(N,P,U,i); if(x>U[i])U[i]=x;} for(int i=n-1;i>=1;i--)if(U[i]<U[i+1])U[i]=U[i+1]; if(d<1e-9)break; if(U[N.sh]>LOSS+1e-9) break; }
  return {V[N.sl],U[N.sh]}; }
static bool dead(const BV&b){return b.v>=TARGET||b.u>LOSS+1e-9;}
static bool fixN(Nd&N){ // propagate all-different of separators
  bool ch=true; while(ch){ch=false; for(int i=1;i<=n;i++){ if(!N.sm[i])return false; if(__builtin_popcount(N.sm[i])==1) for(int j=1;j<=n;j++) if(j!=i&&(N.sm[j]&N.sm[i])){N.sm[j]&=~N.sm[i];ch=true;} } } return true; }
static bool norm(Nd&N,int i){ if(N.o[i]==1){ if(N.Al[i]<=i)N.Al[i]=i+1; if(N.Rh[i]>=i)N.Rh[i]=i-1; } if(N.o[i]==2){ if(n==6){ if(N.Al[i]<1)N.Al[i]=1; if(N.Rh[i]>6)N.Rh[i]=6; } if(N.Ah[i]>=i)N.Ah[i]=i-1; if(N.Rl[i]<=i)N.Rl[i]=i+1; D m=1e9; for(int s=0;s<6;s++)if(N.sm[i]>>s&1)m=min(m,log(1-exp(ga[s]*T0))/ga[s]); m-=1e-9; if(N.tl[i]<m)N.tl[i]=m; if(N.tl[i]>N.th[i])return false; } if(N.o[i]==2&&(i==1||i==n)&&n==6)return false; return N.Al[i]<=N.Ah[i]&&N.Rl[i]<=N.Rh[i]&&N.Al[i]<250&&N.Rl[i]<250; }
static void leaf(const Nd&N){ // everything discrete fixed: evaluate x=th (most fibre), then lower x greedily
  if(N.sl!=N.sh)return; for(int i=1;i<=n;i++) if(__builtin_popcount(N.sm[i])!=1||N.o[i]==3||N.Al[i]!=N.Ah[i]||N.Rl[i]!=N.Rh[i]) return;
  Nd M=N; for(int i=1;i<=n;i++) if(N.o[i]==1) M.tl[i]=M.th[i]; else M.th[i]=M.tl[i]; Pc P; for(int i=1;i<=n;i++)pre(M,i,P.cl[i],P.ch[i],P.a_l[i],P.a_h[i]);
  // exact solve of the two chains
  D v[2]; for(int k=0;k<2;k++){ D A[7][8]={}; for(int i=1;i<=n;i++){ A[i-1][i-1]+=1; D p=k==0?P.cl[i]:P.a_h[i]; int t[2]={N.Al[i],N.Rl[i]}; D w[2]={p,1-p}; for(int q=0;q<2;q++){ if(t[q]==0){ if(k==1)A[i-1][n]+=w[q]; } else if(t[q]==n+1){ if(k==0)A[i-1][n]+=w[q]; } else A[i-1][t[q]-1]-=w[q]; } } for(int i=0;i<n;i++){int p=i;for(int r=i;r<n;r++)if(fabs(A[r][i])>fabs(A[p][i]))p=r; for(int c=0;c<=n;c++)swap(A[i][c],A[p][c]); for(int r=0;r<n;r++)if(r!=i){D f=A[r][i]/A[i][i];for(int c=i;c<=n;c++)A[r][c]-=f*A[i][c];}} v[k]=A[N.sl-1][n]/A[N.sl-1][N.sl-1]; }
  if(v[1]<=LOSS&&v[0]<UB.load()){ lock_guard<mutex> g(mu); if(v[0]<UB.load()){UB=v[0]; printf("point %.12g loss %.9g start %d |",v[0]*.649,v[1],N.sl); for(int i=1;i<=n;i++)printf(" %d:%d->%d/%d x%.9g",i,__builtin_ctz(N.sm[i]),N.Al[i],N.Rl[i],exp(M.tl[i])); printf("\n"); fflush(stdout);} } }
atomic<long> cnt{0}; atomic<long> openc{0}; D TOLR;
static void upd(){ D t=UB.load()*(1-TOLR); if(t<TARGET)TARGET=t; }
struct Ch{int kind,i,n;Nd c[6];BV b[6];int k;};
static bool ev(Nd&c,const Pc&P0,int chi,BV&b){ Pc P=P0; for(int i=1;i<=n;i++) if(chi==0||i==chi) pre(c,i,P.cl[i],P.ch[i],P.a_l[i],P.a_h[i]); b=bnd(c,P); return !dead(b); }
static bool process(Nd N,vector<Nd>&out){ // returns children; loops while a single child remains
 for(int loop=0;loop<400;loop++){
  cnt++; upd(); Pc P; for(int i=1;i<=n;i++)pre(N,i,P.cl[i],P.ch[i],P.a_l[i],P.a_h[i]); BV b=bnd(N,P); if(dead(b))return false; leaf(N);
  D bs=-1; static thread_local vector<Nd> best,cur; best.clear(); bool single=false; D lv=log(max(b.v,1e-12));
  auto cons=[&](vector<Nd>&C,int chi,D w){ D s=1e9; size_t m=0; for(auto&c:C){ BV q; if(!ev(c,P,chi,q))continue; D g=(log(max(q.v,1e-12))-lv)+ (q.u-b.u)/LOSS*2; s=min(s,g); C[m++]=c;} C.resize(m); if(m<=1){best=C;single=true;return true;} s=s*w; D sc=(s+1e-6)/log2((D)m+0.0001); if(m==2)sc=s+1e-6; if(sc>bs){bs=sc;best=C;} return false; };
  bool done=false;
  if(N.sl<N.sh){ cur.clear(); for(int s=N.sl;s<=N.sh;s++){Nd c=N;c.sl=c.sh=s;cur.push_back(c);} done=cons(cur,-1,1); }
  for(int i=1;i<=n&&!done;i++){
    if(N.o[i]==3){ cur.clear(); for(int o=1;o<=2;o++){Nd c=N;c.o[i]=o;if(norm(c,i))cur.push_back(c);} if((done=cons(cur,-1,1)))break; }
    if(N.o[i]!=3&&N.Al[i]<N.Ah[i]) for(int m=N.Al[i];m<N.Ah[i]&&!done;m++){ cur.clear(); Nd c=N;c.Ah[i]=m;cur.push_back(c);c=N;c.Al[i]=m+1;cur.push_back(c); done=cons(cur,-1,1); } if(done)break;
    if(N.o[i]!=3&&N.Rl[i]<N.Rh[i]) for(int m=N.Rl[i];m<N.Rh[i]&&!done;m++){ cur.clear(); Nd c=N;c.Rh[i]=m;cur.push_back(c);c=N;c.Rl[i]=m+1;cur.push_back(c); done=cons(cur,-1,1); } if(done)break;
    if(__builtin_popcount(N.sm[i])>1){ cur.clear(); for(int s=0;s<6;s++)if(N.sm[i]>>s&1){Nd c=N;c.sm[i]=1<<s;if(fixN(c)){bool k=true;for(int j=1;j<=n;j++)if(c.o[j]==2&&!norm(c,j))k=false;if(k)cur.push_back(c);}} if((done=cons(cur,0,1)))break; }
    if(N.th[i]-N.tl[i]>1e-9) for(int f=0;f<3&&!done;f++){ D fr=f==0?.5:f==1?.1:.9; D m=N.tl[i]+fr*(N.th[i]-N.tl[i]); cur.clear(); Nd c=N;c.th[i]=m;cur.push_back(c);c=N;c.tl[i]=m;cur.push_back(c); done=cons(cur,i,1); if(done&&best.size()==1&&f>0){} } if(done)break; }
  if(done){ if(best.empty())return false; N=best[0]; continue; }
  if(best.empty()){ lock_guard<mutex> g(mu); printf("UNRESOLVED leaf start %d-%d v %.12g (target %.12g) u %.9g |",N.sl,N.sh,b.v*.649,TARGET*.649,b.u); for(int i=1;i<=n;i++)printf(" %d: sep mask %d o%d acc %d-%d rej %d-%d x %.9g-%.9g;",i,N.sm[i],N.o[i],N.Al[i],N.Ah[i],N.Rl[i],N.Rh[i],exp(N.tl[i]),exp(N.th[i])); printf("\n"); openc++; return false; }
  for(auto&c:best)out.push_back(c); return true; }
 out.push_back(N); return true; }
int main(int argc,char**v){ n=atoi(v[1]); int nt=atoi(v[2]); TOLR=atof(v[3]); D sec=atof(v[4]); UB=atof(v[5])/.649; bool rev=argc>6?atoi(v[6]):1; TARGET=UB*(1-TOLR); Nd R; for(int i=1;i<=n;i++){R.sm[i]=63;R.o[i]=rev?3:1;R.Al[i]=0;R.Ah[i]=n+1;R.Rl[i]=0;R.Rh[i]=n+1;R.tl[i]=T0;R.th[i]=T1; if(!rev)norm(R,i);} R.sl=1;R.sh=n; if(argc>8){ int pat=atoi(v[8]); for(int i=1;i<=n;i++){R.o[i]=(pat>>(i-1)&1)?2:1; norm(R,i);} }
  if(argc>7&&atol(v[7])>0){ mt19937_64 g(5); uniform_real_distribution<D> u(0,1); long nt_=0,bad=0,feas=0,rv=0,badk[7]={0}; D worst=0; TARGET=1e8; LOSS=1e8; for(long it=0;it<atol(v[7]);it++){ n=1+g()%6; Nd N; int pm[6]={0,1,2,3,4,5}; shuffle(pm,pm+6,g); D x[7]; D A[2][7][8]={}; for(int i=1;i<=n;i++){ N.o[i]=(u(g)<.2)?2:1; int a,r; if(N.o[i]==1){a=i+1+g()%(n+1-i);r=g()%i;}else{a=g()%i;r=i+1+g()%(n+1-i);} N.sm[i]=1<<pm[i-1]; x[i]=T0+(T1-T0)*u(g); if(N.o[i]==1&&u(g)<.6)x[i]=T0; D m=log(1-exp(ga[pm[i-1]]*T0))/ga[pm[i-1]]; if(N.o[i]==2)x[i]=m+(T1-m)*u(g); N.Al[i]=N.Ah[i]=a;N.Rl[i]=N.Rh[i]=r;N.tl[i]=N.th[i]=x[i]; for(int k=0;k<2;k++){ D p=exp((k?al:ga)[pm[i-1]]*x[i]); A[k][i-1][i-1]+=1; int t[2]={a,r}; D w[2]={p,1-p}; for(int q=0;q<2;q++){ if(t[q]==0){if(k==1)A[k][i-1][n]+=w[q];} else if(t[q]==n+1){if(k==0)A[k][i-1][n]+=w[q];} else A[k][i-1][t[q]-1]-=w[q]; } } }
     D val[2][7]; for(int k=0;k<2;k++){ auto&B=A[k]; for(int i=0;i<n;i++)for(int r=0;r<n;r++)if(r!=i){D f=B[r][i]/B[i][i];for(int c=i;c<=n;c++)B[r][c]-=f*B[i][c];} for(int i=0;i<n;i++)val[k][i+1]=B[i][n]/B[i][i]; } bool ord=true; for(int i=1;i<n;i++)if(val[0][i]>val[0][i+1]||val[1][i]<val[1][i+1])ord=false; if(!ord)continue; { bool ex=false; if(n==6)for(int i=1;i<=n;i++)if(N.o[i]==2&&(N.Al[i]==0||N.Rl[i]==7))ex=true; if(ex){feas++;continue;} } nt_++; for(int i=1;i<=n;i++)if(N.o[i]==2)rv++; int st=1+g()%n; N.sl=N.sh=st;
     Nd M=N; for(int i=1;i<=n;i++){ if(u(g)<.5)M.sm[i]|=g()%64; if(u(g)<.4)M.o[i]=3; if(u(g)<.5){M.Al[i]=g()%(N.Al[i]+1);M.Ah[i]=N.Ah[i]+g()%(n+2-N.Ah[i]);} if(u(g)<.5){M.Rl[i]=g()%(N.Rl[i]+1);M.Rh[i]=N.Rh[i]+g()%(n+2-N.Rh[i]);} D w=(T1-T0)*pow(u(g),3); M.tl[i]=max(T0,x[i]-w*u(g));M.th[i]=min(T1,x[i]+w*u(g)); if(M.o[i]!=3)norm(M,i);} if(u(g)<.4){M.sl=1+g()%st;M.sh=st+g()%(n+1-st);} Pc P; for(int i=1;i<=n;i++)pre(M,i,P.cl[i],P.ch[i],P.a_l[i],P.a_h[i]); BV b=bnd(M,P); D e=max(b.v/val[0][st]-1,b.u-val[1][st]); worst=max(worst,e); if(e>1e-9){bad++;badk[n]++;} }
   printf("soundness: %ld ordered random networks (%ld reversed separators, %ld skipped by the converter rule), bound above true value %ld (n=6: %ld), worst excess %.2e\n",nt_,rv,feas,bad,badk[6],worst); return 0; }
 vector<Nd> q={R}; size_t h=0; while(h<q.size()&&q.size()-h<20000&&h<200000){ vector<Nd> o; Nd N=q[h++]; process(N,o); for(auto&c:o)q.push_back(c); } q.erase(q.begin(),q.begin()+h); { mt19937 g(1); shuffle(q.begin(),q.end(),g);} printf("n %d roots %zu nodes %ld\n",n,q.size(),cnt.load()); fflush(stdout);
  atomic<size_t> nx{0}; atomic<bool> stop{false}; auto t0=time(0); vector<thread> T; atomic<long> fin{0}; for(int t=0;t<nt;t++)T.emplace_back([&]{ for(size_t k;(k=nx++)<q.size();){ vector<Nd> st={q[k]}; while(!st.empty()){ if(stop)return; Nd N=st.back();st.pop_back(); process(N,st);} fin++; } }); 
  thread W([&]{ while(fin<(long)q.size()){ this_thread::sleep_for(chrono::seconds(1)); D e=time(0)-t0; if(e>sec){stop=true;return;} if((long)e%20==0){printf("  %.0fs done %ld/%zu nodes %ld\n",e,fin.load(),q.size(),cnt.load());fflush(stdout);} } }); for(auto&t:T)t.join(); W.join();
  printf("n %d %s: roots done %ld/%zu nodes %ld unresolved %ld UB %.12g lower bound claimed %.12g\n",n,fin==(long)q.size()&&!openc?"COMPLETE":"incomplete",fin.load(),q.size(),cnt.load(),openc.load(),UB*.649,TARGET*.649); }
