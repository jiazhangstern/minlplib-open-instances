// tree.cpp: sign and position tree for densitymod.   ./tree MODE ...
//  test SEED N          print random sign patterns with LP value, certified value, pivots
//  dive TAU N SEED NCS NCP   Knuth estimate of the tree size
#include "lp.h"
#include <chrono>
#include <random>
double W,F[105]; double Bt[384][112];
static double now(){ return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
void load(){ FILE*f=fopen("dm.bin","rb"); if(!f) exit(1); static double b[105][384]; if(fread(&W,8,1,f)!=1||fread(F,8,105,f)!=105||fread(b,8,105*384,f)!=105*384) exit(2); fclose(f); memset(Bt,0,sizeof Bt); for(int i=0;i<105;i++) for(int p=0;p<384;p++) Bt[p][i]=Bi[i][p]=b[i][p]; }
struct Dec{ int j,s; double v; int st; }; // j<105: sign of reflection j ; else position variable j-105 -> s=+1 one, -1 zero
int NCS=4,NCP=4; long nlp=0,npv=0;
void apply(LP&L,int j,int s){ if(j<R) L.sign(j,s); else { int v=j-R,q=v/K,p=v%K; // implications: b=1 => a=1, c=1 => b=1 ; a=0 => b=0 => c=0
   if(s>0) for(int z=q;z>=0;z--) L.fixv(z*K+p,1); else for(int z=q;z<3;z++) L.fixv(z*K+p,-1); } }
bool countbad(const LP&L){ for(int q=0;q<3;q++){ int n=0; for(int p=0;p<K;p++) n+=L.st[q][p]>0; if(n>CN[q]) return true; } return false; }
int solve(LP&L,double tau,double&v){ nlp++; long p0=L.piv; if(countbad(L)){ v=1e30; return 1; } int r=L.solve(tau,2000); npv+=L.piv-p0; v=r==1?1e30:L.obj; if(r==2) v=0; return r; }
static LP*tmp(){ static thread_local LP*t=nullptr; if(!t) t=(LP*)aligned_alloc(64,(sizeof(LP)+63)/64*64); return t; }
struct Ch{ int j; double v[2]; int r[2]; };
// choose the branching: returns false if nothing is fractional or open (then the point is a true one)
bool choose(LP&L,double tau,double v0,Ch&bc){ double x[R],rho[K]; L.primal(x,rho); vector<pair<double,int>> c; for(int i=0;i<R;i++) if(L.sg[i]==0){ double g=F[i]-fabs(x[i]); if(g>1e-7) c.push_back({-g,i}); } 
 int lim=NCS; if(c.empty()){ lim=NCP; for(int j=0;j<NS;j++) if(L.st[j/K][j%K]==0){ double y=L.pos[j]>=0?L.xB[L.pos[j]]:L.val(j); double fr=min(y,1-y); if(fr>1e-7) c.push_back({-fr*WQ[j/K],R+j}); } } if(c.empty()) return false;
 sort(c.begin(),c.end()); if((int)c.size()>lim) c.resize(lim); double best=-1; LP*t=tmp(); for(auto&e:c){ Ch h; h.j=e.second; for(int s=0;s<2;s++){ memcpy(t,&L,sizeof(LP)); t->piv=0; apply(*t,h.j,s?-1:1); h.r[s]=solve(*t,tau,h.v[s]); if(h.r[s]==2) h.v[s]=v0; } double a=min(h.v[0],tau)-v0,b=min(h.v[1],tau)-v0; double sc=max(a,1e-7*tau)*max(b,1e-7*tau); if(h.r[0]==1&&h.r[1]==1) sc=1e9; else if(h.r[0]==1||h.r[1]==1) sc+=1; if(sc>best){ best=sc; bc=h; } if(sc>=1e9||sc>=1) break; } return true; }
#include <thread>
#include <atomic>
#include <mutex>
#include <map>
#include <string>
typedef vector<pair<signed char,int>> Dv; // (s, j)
int ORD=0; double TAU; atomic<long> gLP(0),gCut(0),gTrouble(0),gPt(0),gPos(0); mutex mu; string NAME; double bestpt=1e30;
static LP*alloc(){ return (LP*)aligned_alloc(64,(sizeof(LP)+63)/64*64); }
// candidates for branching, best first; empty: the relaxed point is a true one
void cands(LP&L,vector<pair<double,int>>&c){ double x[R],rho[K]; L.primal(x,rho); c.clear(); for(int i=0;i<R;i++) if(L.sg[i]==0){ double g=F[i]-fabs(x[i]); if(g>1e-7) c.push_back({ORD==0?-g:ORD==1?-F[i]-1e-3*g:-g*F[i],i}); }
 if(c.empty()) for(int j=0;j<NS;j++) if(L.st[j/K][j%K]==0){ double y=L.pos[j]>=0?L.xB[L.pos[j]]:L.val(j); double fr=min(y,1-y); if(fr>1e-7) c.push_back({-fr*WQ[j/K],R+j}); } sort(c.begin(),c.end()); }
struct Wk{ vector<LP*> st; long nodes=0,lps=0,cut=0,trouble=0,posn=0; LP*at(int k){ while((int)st.size()<=k) st.push_back(alloc()); return st[k]; } 
 // solve; on trouble start again from the first basis
 int sol(LP&L){ lps++; if(countbad(L)) return 1; int r=L.solve(TAU,3000); if(r==2){ trouble++; signed char sg[R],s3[3][K]; memcpy(sg,L.sg,sizeof sg); memcpy(s3,L.st,sizeof s3); L.init(); for(int i=0;i<R;i++) if(sg[i]) L.sign(i,sg[i]); for(int j=0;j<NS;j++) if(s3[j/K][j%K]) L.fixv(j,s3[j/K][j%K]); r=L.solve(TAU,20000); } return r; }
 // branching variable; -1: true point
 int pick(LP&L,int r){ if(r==2){ for(int i=0;i<R;i++) if(!L.sg[i]) return i; for(int j=0;j<NS;j++) if(!L.st[j/K][j%K]) return R+j; return -1; } vector<pair<double,int>> c; cands(L,c); if(c.empty()) return -1; int lim=c[0].second<R?NCS:NCP; if(lim<=1||c.size()==1) return c[0].second; if((int)c.size()>lim) c.resize(lim); double v0=L.obj,best=-1; int bj=c[0].second; LP*t=at(0); for(auto&e:c){ double g[2]; int rr[2]; for(int s=0;s<2;s++){ memcpy(t,&L,sizeof(LP)); apply(*t,e.second,s?-1:1); rr[s]=sol(*t); g[s]=rr[s]==1?TAU-v0:rr[s]==2?0:t->obj-v0; } double sc=max(g[0],1e-3*TAU)*max(g[1],1e-3*TAU); if(rr[0]==1&&rr[1]==1) return e.second; if(rr[0]==1||rr[1]==1) sc+=1; if(sc>best) best=sc,bj=e.second; if(best>=1) break; } return bj; }
 void point(LP&L){ gPt++; double x[R],rho[K]; L.primal(x,rho); double v=0; for(int i=0;i<R;i++) v+=W*fabs(F[i]-fabs(x[i])); lock_guard<mutex> l(mu); if(v<bestpt){ bestpt=v; printf("POINT value %.10f\n",v); fflush(stdout); FILE*f=fopen((NAME+".pt").c_str(),"a"); fprintf(f,"%.12f",v); for(int p=0;p<K;p++) fprintf(f," %.4f",rho[p]); fprintf(f,"\n"); fclose(f); } }
 void dfs(int k,int r){ // node in at(k), solved, not cut
  nodes++; LP&L=*at(k); int j=pick(L,r); if(j<0){ point(L); return; } if(j>=R) posn++; int f=0; if(j<R){ double x[R],rho[K]; L.primal(x,rho); f=x[j]<0; } for(int z=0;z<2;z++){ at(k+1); LP*c=st[k+1]; memcpy(c,st[k],sizeof(LP)); apply(*c,j,(z^f)?-1:1); int q=sol(*c); if(q==1){ cut++; continue; } dfs(k+1,q); } } };
void setnode(Wk&w,const Dv&D){ LP&L=*w.at(1); L.init(); for(auto&d:D) apply(L,d.second,d.first); }
int runmain(int ac,char**av){ // run NAME TAU THREADS NTASKS NCS NCP ORD
 NAME=av[2]; TAU=atof(av[3]); int nt=atoi(av[4]),NT=atoi(av[5]); NCS=atoi(av[6]); NCP=atoi(av[7]); ORD=atoi(av[8]); double t0=now(); Wk w; vector<Dv> T; long n0=0,c0=0;
 // split the open node with the lowest LP value until there are NT open nodes (deterministic, so a restart finds the same tasks)
 { multimap<double,Dv> Q; Q.insert({0.,Dv()}); while(!Q.empty()&&Q.size()<(size_t)NT){ Dv D=Q.begin()->second; Q.erase(Q.begin()); setnode(w,D); int r=w.sol(*w.at(1)); if(r==1){ c0++; continue; } n0++; int j=w.pick(*w.at(1),r); if(j<0){ w.point(*w.at(1)); continue; } for(int s=0;s<2;s++){ Dv E=D; E.push_back({(signed char)(s?-1:1),j}); memcpy(w.at(2),w.at(1),sizeof(LP)); apply(*w.at(2),j,s?-1:1); int q=w.sol(*w.at(2)); if(q==1){ c0++; continue; } Q.insert({q==0?w.at(2)->obj:0.,E}); } } for(auto&q:Q) T.push_back(q.second); }
 map<int,string> done; string lf=NAME+".log"; long N=n0,C=c0,P=0,Tr=w.trouble; { FILE*f=fopen(lf.c_str(),"r"); if(f){ char b[300]; while(fgets(b,300,f)){ int id; long a,c,p,t; if(sscanf(b,"T %d %ld %ld %ld %ld",&id,&a,&c,&p,&t)==5&&strchr(b,'\n')&&!done.count(id)){ done[id]=b; N+=a; C+=c; P+=p; Tr+=t; } } fclose(f); } }
 printf("tau %g: %zu tasks after %ld nodes (%.1fs), %zu done before\n",TAU,T.size(),n0,now()-t0,done.size()); fflush(stdout); FILE*lg=fopen(lf.c_str(),"a"); atomic<int> nx(0); int nd=done.size(); double last=now(); vector<thread> th;
 for(int t=0;t<nt;t++) th.emplace_back([&]{ Wk w; int i; while((i=nx++)<(int)T.size()){ if(done.count(i)) continue; w.nodes=w.cut=w.posn=w.trouble=0; setnode(w,T[i]); int r=w.sol(*w.at(1)); if(r==1) w.cut++; else w.dfs(1,r); lock_guard<mutex> l(mu); fprintf(lg,"T %d %ld %ld %ld %ld\n",i,w.nodes,w.cut,w.posn,w.trouble); fflush(lg); N+=w.nodes; C+=w.cut; P+=w.posn; Tr+=w.trouble; nd++; gLP+=w.lps; w.lps=0; if(now()-last>30){ last=now(); printf("%d of %zu tasks, nodes %ld, cut leaves %ld, position nodes %ld, LP restarts %ld, %.0fs\n",nd,T.size(),N,C,P,Tr,now()-t0); fflush(stdout); } } });
 for(auto&t:th) t.join(); printf("%s misfit >= %g : tasks %d of %zu, nodes %ld, certified leaves %ld (nodes+1 = %ld), position nodes %ld, LP restarts %ld, best point met %.10g, %.0fs\n",bestpt<TAU?"DONE, but points below TAU found:":"PROVED",TAU,nd,T.size(),N,C,N+1,P,Tr,bestpt,now()-t0); fclose(lg); return 0; }
int main(int ac,char**av){ load(); LP::perturb(1e-7,12345); if(string(av[1])=="run") return runmain(ac,av); string m=av[1]; LP*L=(LP*)aligned_alloc(64,(sizeof(LP)+63)/64*64); 
 if(m=="test"){ mt19937 g(atoi(av[2])); int N=atoi(av[3]); FILE*o=fopen("test.txt","w"); double t0=now(); L->init(); for(int k=0;k<N;k++){ int n=1+g()%40; vector<pair<int,int>> D; for(int z=0;z<n;z++) D.push_back({g()%5?(int)(g()%R):(int)(R+g()%NS),g()%4?1:-1}); L->init(); for(auto&d:D){ if(d.first>=R&&(L->st[(d.first-R)/K][(d.first-R)%K]!=0)) continue; apply(*L,d.first,d.second); } if(countbad(*L)) continue; long p0=L->piv; int r=L->solve(1e9,5000); double y[MP]; L->duals(y); double c=certify(y,L->sg,L->st); fprintf(o,"%.12g",L->obj); for(int i=0;i<R;i++) fprintf(o," %d",L->sg[i]); for(int q=0;q<3;q++) for(int p=0;p<K;p++) fprintf(o," %d",L->st[q][p]); fprintf(o,"\n"); if(k<12) printf("status %d value %.9f certified %.9f pivots %ld refactor %ld\n",r,L->obj,c,L->piv-p0,L->refa); if(r!=0||fabs(c-L->obj)>1e-7) printf("  PROBLEM case %d status %d obj %.9g cert %.9g\n",k,r,L->obj,c); } fclose(o); printf("%ld pivots %.2fs, %.2f us per pivot\n",L->piv,now()-t0,1e6*(now()-t0)/L->piv); return 0; }
 if(m=="dive"){ double tau=atof(av[2]); int N=atoi(av[3]); mt19937 g(atoi(av[4])); NCS=atoi(av[5]); NCP=atoi(av[6]); double t0=now(),sum=0,sumt=0; LP*r0=(LP*)aligned_alloc(64,(sizeof(LP)+63)/64*64); r0->init(); if(ac>7){ FILE*f=fopen("best.txt","r"); int z,ns=atoi(av[7]); vector<pair<double,int>> o; vector<int> S(R); for(int i=0;i<R;i++){ if(fscanf(f,"%d",&z)!=1) return 3; S[i]=z; o.push_back({-F[i],i}); } fclose(f); sort(o.begin(),o.end()); for(int k=0;k<ns;k++) r0->sign(o[k].second,S[o[k].second]); } double v; int st=solve(*r0,tau,v); printf("root %d %.8f\n",st,v); vector<double> E; double mx=0; int npos=0,nfull=0;
   for(int k=0;k<N;k++){ memcpy(L,r0,sizeof(LP)); double w=1,size=1; int ds=0,dp=0; double vv=v; double wp=0; while(true){ Ch c; if(!choose(*L,tau,vv,c)){ printf("  POINT with value %.8f\n",vv); nfull++; break; } if(c.j<R) ds++; else { if(!dp) npos++,wp=w; dp++; } int n=(c.r[0]!=1)+(c.r[1]!=1); size+=2*w; if(!n) break; int s=n==2?g()%2:(c.r[0]!=1?0:1); w*=n; apply(*L,c.j,s?-1:1); if(solve(*L,tau,vv)==1) break; } E.push_back(size); sum+=size; mx=max(mx,size); if(N<=40) printf("dive %d signs %d positions %d size %.3g weight at first position branch %.3g\n",k,ds,dp,size,wp); }
   double T=now()-t0; printf("tau %g dives %d mean size %.4g max %.3g  dives that branched on positions %d  LPs %ld pivots/LP %.1f us/LP %.1f\n",tau,N,sum/N,mx,npos,nlp,(double)npv/nlp,1e6*T/nlp); return 0; }
}
