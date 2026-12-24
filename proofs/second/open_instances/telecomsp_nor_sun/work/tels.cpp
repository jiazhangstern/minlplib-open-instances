// shared-backup routing: ruin & recreate with annealing.  tels SECONDS SEED T0 T1 [start file]
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>
#include <random>
#include <cstring>
#include <string>
using namespace std; const int NN=27,NA=102,NF=51; int K; int T[NA],H[NA],lk[NA],ES[NA]; double c[NA]; vector<int> out_[NN]; struct Dm{int s,t,d;}; vector<Dm> dm; struct Path{ vector<int> a; double c; unsigned long long m; }; vector<vector<Path>> cand; 
int W[NA],R[NA][NF],S[NA]; vector<vector<int>> X,Y; mt19937_64 rng;
double U(){ return (rng()>>11)*(1.0/9007199254740992.0); }
void upd(int k,int sg){ int d=dm[k].d*sg; for(int a:X[k]) W[a]+=d; for(int a:Y[k]){ for(int e:X[k]) if(e<NF) R[a][e]+=d; int m=0; for(int e=0;e<NF;e++) m=max(m,R[a][e]); S[a]=m; } }
double cost(){ double v=0; for(int a=0;a<NA;a++) v+=c[a]*(W[a]+S[a]); return v; }
void enumerate(int s,int t,vector<Path>&P,double lim){ vector<int> st; vector<char> vis(NN,0); struct F{ static void go(int v,int t,double len,double lim,vector<int>&st,vector<char>&vis,vector<Path>&P,double*ds){ if(v==t){ Path p; p.a=st; p.c=len; p.m=0; for(int a:st) p.m|=1ULL<<lk[a]; P.push_back(p); return; } if(P.size()>400000) return; vis[v]=1; for(int a:out_[v]) if(!vis[H[a]]&&len+c[a]+ds[H[a]]<=lim){ st.push_back(a); go(H[a],t,len+c[a],lim,st,vis,P,ds); st.pop_back(); } vis[v]=0; } }; double ds[NN]; for(int i=0;i<NN;i++) ds[i]=1e9; ds[t]=0; for(int r=0;r<NN;r++) for(int a=0;a<NA;a++) ds[T[a]]=min(ds[T[a]],ds[H[a]]+c[a]); F::go(s,t,0,lim*ds[s],st,vis,P,ds); sort(P.begin(),P.end(),[](const Path&a,const Path&b){return a.c<b.c;}); }
double insert_(int k,double noise){ int s=dm[k].s,t=dm[k].t,d=dm[k].d; double best=1e18; int bi=-1; vector<int> by; double yc[NA]; static thread_local int pr[NN]; 
  for(size_t i=0;i<cand[k].size();i++){ Path&p=cand[k][i]; double cx=p.c*d; if(cx>=best) break; int es[NN],ne=0; for(int a:p.a) if(a<NF) es[ne++]=a; double ds[NN]; bool dn[NN]; for(int j=0;j<NN;j++) ds[j]=1e18,dn[j]=0; ds[s]=0; bool ok=false; while(true){ int v=-1; for(int j=0;j<NN;j++) if(!dn[j]&&(v<0||ds[j]<ds[v])) v=j; if(v<0||ds[v]>=1e17||cx+ds[v]>=best) break; if(v==t){ ok=true; break; } dn[v]=1; for(int a:out_[v]) if(!(p.m>>lk[a]&1)&&!dn[H[a]]){ int m=0; for(int q=0;q<ne;q++) m=max(m,R[a][es[q]]+d); double w=m>S[a]?(m-S[a])*c[a]:0; w+=1e-7*c[a]; if(ds[v]+w<ds[H[a]]){ ds[H[a]]=ds[v]+w; pr[H[a]]=a; } } }
    if(!ok) continue; double tot=(cx+ds[t])*(1+noise*U()); if(tot<best){ best=tot; bi=i; by.clear(); for(int v=t;v!=s;v=T[pr[v]]) by.push_back(pr[v]); } }
  if(bi<0) return 1e18; X[k]=cand[k][bi].a; Y[k]=by; upd(k,1); return best; }
int main(int ac,char**av){ double tl=atof(av[1]); int seed=atoi(av[2]); double T0=atof(av[3]),T1=atof(av[4]); rng.seed(seed); FILE*f=fopen("work/tel.txt","r"); int nn,na,nl; if(fscanf(f,"%d %d %d %d",&nn,&na,&nl,&K)!=4) return 1; for(int a=0;a<NA;a++){ if(fscanf(f,"%d %d %d %lf %d",T+a,H+a,lk+a,c+a,ES+a)!=5) return 1; if(ES[a]!=(a<NF)) return 2; out_[T[a]].push_back(a); } dm.resize(K); for(auto&d:dm){ int z; if(fscanf(f,"%d %d %d %d",&d.s,&d.t,&d.d,&z)!=4||z!=d.d) return 3; d.d/=2; } X.resize(K); Y.resize(K); cand.resize(K);
 for(int k=0;k<K;k++) for(int w=0;w<2;w++){ int n; if(fscanf(f,"%d",&n)!=1) return 4; auto&V=w?Y[k]:X[k]; V.resize(n); for(int&v:V) if(fscanf(f,"%d",&v)!=1) return 5; }
 if(ac>5){ FILE*g=fopen(av[5],"r"); if(g) for(int k=0;k<K;k++) for(int w=0;w<2;w++){ int n; if(fscanf(g,"%d",&n)!=1) return 4; auto&V=w?Y[k]:X[k]; V.resize(n); for(int&v:V) if(fscanf(g,"%d",&v)!=1) return 5; } }
 size_t mx=0; for(int k=0;k<K;k++){ double lim=1.6; while(true){ cand[k].clear(); enumerate(dm[k].s,dm[k].t,cand[k],lim); if(cand[k].size()>=300||lim>6) break; lim*=1.3; } if(cand[k].size()>1500) cand[k].resize(1500); mx=max(mx,cand[k].size()); }
 for(int k=0;k<K;k++) upd(k,1); double cur=cost(),best=cur; printf("start %.4f max cand %zu\n",cur,mx); fflush(stdout); auto bX=X,bY=Y; auto t0=chrono::steady_clock::now(); long it=0; double last=0; char fn[99]; sprintf(fn,"work/tel_best_%d.txt",seed);
 while(true){ double el=chrono::duration<double>(chrono::steady_clock::now()-t0).count(); if(el>tl) break; double Te=T0*pow(T1/T0,el/tl); int q=1+(int)(U()*(U()<.15?20:6)); vector<int> rm; double r=U(); if(r<.4){ while((int)rm.size()<q){ int k=rng()%K; if(find(rm.begin(),rm.end(),k)==rm.end()) rm.push_back(k); } } else { int a=rng()%NA; vector<int> z; for(int k=0;k<K;k++){ bool in=false; for(int b:(r<.7?X[k]:Y[k])) in|=b==a; if(in) z.push_back(k); } shuffle(z.begin(),z.end(),rng); for(int i=0;i<q&&i<(int)z.size();i++) rm.push_back(z[i]); if(rm.empty()) continue; }
  vector<vector<int>> ox,oy; for(int k:rm){ ox.push_back(X[k]); oy.push_back(Y[k]); upd(k,-1); } vector<int> od(rm.size()); for(size_t i=0;i<od.size();i++) od[i]=i; if(U()<.5) shuffle(od.begin(),od.end(),rng); else sort(od.begin(),od.end(),[&](int a,int b){return dm[rm[a]].d>dm[rm[b]].d;}); double nz=U()<.5?0:.03; for(int i:od) insert_(rm[i],nz); double nw=cost(); it++;
  if(nw<=cur||U()<exp((cur-nw)/Te)){ cur=nw; if(cur<best-1e-6){ best=cur; bX=X; bY=Y; } } else { for(int k:rm) upd(k,-1); for(size_t i=0;i<rm.size();i++){ X[rm[i]]=ox[i]; Y[rm[i]]=oy[i]; upd(rm[i],1); } }
  if(el-last>tl/8){ last=el; printf("T %.1f it %ld cur %.2f best %.4f %.0fs\n",Te,it,cur,best,el); fflush(stdout); FILE*g=fopen(fn,"w"); for(int k=0;k<K;k++) for(int w=0;w<2;w++){ auto&V=w?bY[k]:bX[k]; fprintf(g,"%zu",V.size()); for(int v:V) fprintf(g," %d",v); fprintf(g,"\n"); } fclose(g); } }
 FILE*g=fopen(fn,"w"); for(int k=0;k<K;k++) for(int w=0;w<2;w++){ auto&V=w?bY[k]:bX[k]; fprintf(g,"%zu",V.size()); for(int v:V) fprintf(g," %d",v); fprintf(g,"\n"); } fclose(g); printf("TEL seed %d best %.4f its %ld\n",seed,best,it); }
