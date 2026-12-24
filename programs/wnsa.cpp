// wnsa.cpp file seconds seed [start file]: pipe-size design by simulated annealing with a sparse Newton hydraulic solver
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <chrono>
#include <cstring>
using namespace std; typedef double D; static int N,M,C; static vector<D> dem,lo,up; static vector<int> fx; static vector<int> a_,b_; static vector<D> K,vf; static vector<vector<D>> ar,co; static const D EX=1/1.852;
static vector<int> ord,pos; static vector<vector<int>> col; static vector<vector<D>> L; // LDL^T with symbolic structure
static void sym(){ vector<vector<char>> G(N,vector<char>(N,0)); for(int p=0;p<M;p++)if(!fx[a_[p]]&&!fx[b_[p]])G[a_[p]][b_[p]]=G[b_[p]][a_[p]]=1; vector<char> dn(N,0); for(int i=0;i<N;i++)if(fx[i])dn[i]=1; pos.assign(N,-1); while(true){ int b=-1,bd=1e9; for(int i=0;i<N;i++)if(!dn[i]){int d=0;for(int j=0;j<N;j++)d+=!dn[j]&&G[i][j]; if(d<bd){bd=d;b=i;}} if(b<0)break; dn[b]=1; pos[b]=ord.size(); ord.push_back(b); vector<int> nb; for(int j=0;j<N;j++)if(!dn[j]&&G[b][j])nb.push_back(j); for(int x:nb)for(int y:nb)if(x!=y)G[x][y]=1; col.push_back(nb);} 
  for(auto&c:col){for(int&x:c)x=pos[x]; sort(c.begin(),c.end());} L.resize(col.size()); size_t nz=0; for(size_t i=0;i<col.size();i++){L[i].resize(col[i].size());nz+=col[i].size();} fprintf(stderr,"unknown heads %zu fill %zu\n",ord.size(),nz); }
static vector<D> dg,rh; static vector<int> at_; // position of pipe entry
static vector<pair<int,int>> pe;
struct Res{D cost,sh,vel; bool ok;};
static void solveS(){ int n=ord.size(); for(int i=0;i<n;i++){ D d=dg[i]; for(size_t k=0;k<col[i].size();k++){ int j=col[i][k]; D l=L[i][k]/d; dg[j]-=l*L[i][k]; rh[j]-=l*rh[i]; // update column j with later rows
      auto&cj=col[j]; size_t q=0; for(size_t m=k+1;m<col[i].size();m++){ int r=col[i][m]; while(cj[q]!=r)q++; L[j][q]-=l*L[i][m]; } } } for(int i=n-1;i>=0;i--){ D s=rh[i]; for(size_t k=0;k<col[i].size();k++)s-=L[i][k]*rh[col[i][k]]; rh[i]=s/dg[i]; } }
static Res hyd(const vector<int>&c,vector<D>&h,vector<D>&q,int itmax=60){ int n=ord.size(); // Newton on heads with loss linearised (global gradient algorithm)
  Res r; r.ok=false; for(int it=0;it<itmax;it++){ fill(dg.begin(),dg.end(),0); for(auto&l:L)fill(l.begin(),l.end(),0); for(int i=0;i<n;i++)rh[i]=-dem[ord[i]]; 
     for(int p=0;p<M;p++){ D A=ar[p][c[p]],R=1/(K[p]*pow(A,2.435)); D aq=max(fabs(q[p]),1e-7); D rq=R*pow(aq,.852); D g=1/(1.852*rq); D off=q[p]-g*rq*q[p]; int a=pos[a_[p]],b=pos[b_[p]]; // q_new = off + g (ha-hb)
        if(a>=0){dg[a]+=g;rh[a]-=off;}else rh[b]+=g*h[a_[p]]; if(b>=0){dg[b]+=g;rh[b]+=off;}else rh[a]+=g*h[b_[p]]; if(a>=0&&b>=0)L[pe[p].first][pe[p].second]-=g; }
     solveS(); for(int i=0;i<n;i++)h[ord[i]]=rh[i]; D ch=0,s=0; for(int p=0;p<M;p++){ D A=ar[p][c[p]],R=1/(K[p]*pow(A,2.435)); D aq=max(fabs(q[p]),1e-7); D rq=R*pow(aq,.852); D g=1/(1.852*rq); D nq=q[p]-g*rq*q[p]+g*(h[a_[p]]-h[b_[p]]); ch+=fabs(nq-q[p]);s+=fabs(nq); q[p]=nq; } if(ch<1e-9*s){r.ok=true;break;} }
  r.cost=0;r.sh=0;r.vel=0; for(int p=0;p<M;p++){r.cost+=co[p][c[p]]; r.vel+=max(0.,fabs(q[p])-vf[p]*ar[p][c[p]])/ar[p][c[p]];} for(int i=0;i<N;i++)if(!fx[i])r.sh+=max(0.,lo[i]-h[i])+max(0.,h[i]-up[i]); return r; }
int main(int argc,char**v){ FILE*f=fopen(v[1],"r"); if(fscanf(f,"%d %d %d",&N,&M,&C)!=3)return 1; dem.resize(N);lo.resize(N);up.resize(N);fx.resize(N); for(int i=0;i<N;i++)if(fscanf(f,"%lf %lf %lf %d",&dem[i],&lo[i],&up[i],&fx[i])!=4)return 1; a_.resize(M);b_.resize(M);K.resize(M);vf.resize(M);ar.assign(M,vector<D>(C));co=ar; for(int p=0;p<M;p++){ if(fscanf(f,"%d %d %lf %lf",&a_[p],&b_[p],&K[p],&vf[p])!=4)return 1; for(D&x:ar[p])if(fscanf(f,"%lf",&x)!=1)return 1; for(D&x:co[p])if(fscanf(f,"%lf",&x)!=1)return 1; } fclose(f);
  D TL=atof(v[2]); int seed=atoi(v[3]); mt19937_64 g(seed); uniform_real_distribution<D> U(0,1); sym(); dg.resize(N);rh.resize(N); pe.assign(M,{-1,-1}); for(int p=0;p<M;p++){int a=pos[a_[p]],b=pos[b_[p]]; if(a>=0&&b>=0){int x=min(a,b),y=max(a,b); size_t k=lower_bound(col[x].begin(),col[x].end(),y)-col[x].begin(); pe[p]={x,(int)k};}}
  vector<int> c(M,C-1),best; vector<D> h(N,0),q(M); for(int i=0;i<N;i++)h[i]=fx[i]?lo[i]:up[i]; if(argc>4&&strcmp(v[4],"-")){ FILE*s=fopen(v[4],"r"); for(int p=0;p<M;p++)if(fscanf(s,"%d",&c[p])!=1)return 1; fclose(s);} for(int p=0;p<M;p++)q[p]=.3*ar[p][c[p]]; Res r=hyd(c,h,q,200); D T0f=argc>5?atof(v[5]):.01;
  fprintf(stderr,"start cost %.4f shortage %.4g velocity %.4g ok %d\n",r.cost,r.sh,r.vel,r.ok); D bc=(r.sh+r.vel<1e-7)?r.cost:1e18; if(bc<1e17)best=c; auto t0=chrono::steady_clock::now(); auto el=[&]{return chrono::duration<D>(chrono::steady_clock::now()-t0).count();}; long ev=0; D scale=0; for(int p=0;p<M;p++)scale+=co[p][C/2]; scale/=M; D lam=scale*2; int cyc=0; 
  while(el()<TL){ // one annealing cycle
    D Tl=TL/(argc>6?atof(v[6]):3), t1=el(); D ref=bc<1e17?bc:r.cost; D T00=T0f*ref/sqrt((D)M),T; if(cyc&&best.size()&&U(g)<.7){c=best; for(int p=0;p<M;p++)q[p]=.1*ar[p][c[p]]; r=hyd(c,h,q,200);} auto E=[&](const Res&x){return x.cost+lam*(x.sh+3*x.vel);}; vector<D> h2,q2; vector<int> c2; 
    while(true){ D fr=(el()-t1)/Tl; if(fr>=1||el()>TL)break; T=T00*pow(1e-3,fr); for(int in=0;in<50;in++){ c2=c; int k=U(g)<.55?1:U(g)<.8?2:3; if(k==1){int p=g()%M; int d=U(g)<.6?-1:1; if(U(g)<.15)d*=2; c2[p]+=d; if(c2[p]<0||c2[p]>=C)continue;} else { int p=g()%M; c2[p]+=U(g)<.7?-1:-2; if(c2[p]<0)continue; for(int z=1;z<k;z++){ int p2; if(U(g)<.6){ vector<int> nb; for(int s=0;s<M;s++)if(s!=p&&(a_[s]==a_[p]||a_[s]==b_[p]||b_[s]==a_[p]||b_[s]==b_[p]))nb.push_back(s); if(nb.empty())continue; p2=nb[g()%nb.size()]; } else p2=g()%M; c2[p2]+=U(g)<.8?1:-1; if(c2[p2]<0||c2[p2]>=C){c2[p2]=min(max(c2[p2],0),C-1);} } }
         h2=h;q2=q; Res r2=hyd(c2,h2,q2); ev++; if(!r2.ok)continue; D d=E(r2)-E(r); if(d<=0||U(g)<exp(-d/T)){c=c2;h=h2;q=q2;r=r2; if(r.sh+r.vel<=1e-9&&r.cost<bc-1e-7){bc=r.cost;best=c;}} }
      if(r.sh+r.vel>1e-9)lam*=1.002; else lam*=.9985; lam=min(max(lam,scale*1e-3),scale*1e4); }
    cyc++; printf("seed %d cycle %d best %.6f current %.4f short %.3g evals %ld %.0fs\n",seed,cyc,bc,r.cost,r.sh+r.vel,ev,el()); fflush(stdout); if(best.size()){char fn[300];snprintf(fn,300,"%s.best%d",v[1],seed);FILE*o=fopen(fn,"w");fprintf(o,""); for(int x:best)fprintf(o,"%d ",x); fprintf(o,"\n%.8f\n",bc); fclose(o);} } }
