// complete enumeration of reload patterns for nuclearvb/vc/vd.  ./nucenum NAME TARGET THREADS INNER ORDERSEED [maxtasks]
// 14 nodes (10 weight 1, 4 weight 1/2), 12 slots = 3 trajectories x 4 ages.  items: 10 full nodes + 2 pairs of half nodes (3 pairings).  trajectories are interchangeable: ages-1 items sorted.
// a pattern is discarded when k_c + 20*max|K1 change in the last cycle| < TARGET (converging fixed point), otherwise iterated to 1e-13 and reported
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>
#include <thread>
#include <mutex>
#include <atomic>
#include <string>
#include <chrono>
using namespace std; const int N=16; int ty,n,T,ns; double al,f,Kf,w[N]; alignas(64) double GT[N][N]; int prs[N]; mutex mu; struct Rec{ double k,mx; int it[N]; int pr; }; vector<Rec> found; atomic<long> total(0),unconv(0),cycles(0); double target; int inner; vector<int> half,fulln; double gbest=0; vector<vector<vector<int>>> items(3);
struct W{ alignas(64) double K1[N],R[8][N],K[N],p[N],r2[N]; double mx;
 void reset(){ for(int i=0;i<N;i++) K1[i]=i<n?Kf:0; for(int t=0;t<8;t++) for(int i=0;i<N;i++) R[t][i]=i<n?1./n:0; }
 // sl[slot]=item index ; returns k or -1 when discarded, -2 when not converged
 double run(const vector<vector<int>>&I,const int*sl,double tol,int maxc,bool full){ double k=0; for(int c=1;c<=maxc;c++){ for(int i=0;i<N;i++) K[i]=K1[i]; mx=0; double ch=0; for(int t=0;t<T;t++){ double*r=R[t]; for(int z=0;z<inner;z++){ double s=0; for(int i=0;i<N;i++){ p[i]=K[i]*r[i]; s+=w[i]*p[i]; } s=1/s; for(int i=0;i<N;i++) r2[i]=0; for(int j=0;j<n;j++){ double q=p[j]*s; const double*g=GT[j]; for(int i=0;i<N;i++) r2[i]+=g[i]*q; } k=0; for(int i=0;i<N;i++) k+=w[i]*K[i]*r2[i]; double ik=1/k; for(int i=0;i<N;i++) r2[i]*=ik; if(z==inner-1) for(int i=0;i<n;i++) ch=max(ch,fabs(r2[i]-r[i]*s)); for(int i=0;i<N;i++) r[i]=r2[i]; }
    for(int i=0;i<N;i++){ p[i]=K[i]*r[i]; } for(int i=0;i<n;i++) mx=max(mx,p[i]); if(t+1<T) for(int i=0;i<N;i++) K[i]-=al*p[i]; }
   double d=0; for(int s=0;s<ns;s++){ double v=Kf; if(prs[s]>=0){ const auto&q=I[sl[prs[s]]]; v=0; for(int a:q) v+=w[a]*K[a]; } for(int a:I[sl[s]]){ d=max(d,fabs(v-K1[a])); K1[a]=v; } }
   if(!full&&c>=2&&k+20*max(d,ch)<target){ cycles+=c; return -1; } if(d<tol&&ch<tol){ cycles+=c; return k; } } return -2; } };
int main(int ac,char**av){ string nm=av[1]; target=atof(av[2]); int nt=atoi(av[3]); inner=atoi(av[4]); int os=atoi(av[5]); long mt=ac>6?atol(av[6]):1000000; FILE*g=fopen(("work/nuc/"+nm+".txt").c_str(),"r"); if(fscanf(g,"%d %d %d %lf %lf %lf",&ty,&n,&T,&al,&f,&Kf)!=6||ty!=1||n!=14) return 1; for(int i=0;i<n;i++) if(fscanf(g,"%lf",w+i)!=1) return 1; for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(fscanf(g,"%lf",&GT[j][i])!=1) return 1; if(fscanf(g,"%d",&ns)!=1) return 1; for(int s=0;s<ns;s++) if(fscanf(g,"%d",prs+s)!=1) return 1; fclose(g); if(ns!=12) return 1; for(int s=0;s<12;s++) if(prs[s]!=(s<3?-1:s-3)) return 1;
 for(int i=0;i<n;i++) (w[i]==.5?half:fulln).push_back(i); if(half.size()!=4||fulln.size()!=10) return 1; mt19937 rg(os); if(os) shuffle(fulln.begin(),fulln.end(),rg); int P[3][4]={{0,1,2,3},{0,2,1,3},{0,3,1,2}}; for(int q=0;q<3;q++){ for(int i:fulln) items[q].push_back({i}); items[q].push_back({half[P[q][0]],half[P[q][1]]}); items[q].push_back({half[P[q][2]],half[P[q][3]]}); if(os) shuffle(items[q].begin(),items[q].end(),rg); }
 struct Tk{int q,a,b,c;}; vector<Tk> tk; for(int q=0;q<1;q++) for(int a=0;a<12;a++) for(int b=a+1;b<12;b++) for(int c=b+1;c<12;c++) tk.push_back({q,a,b,c}); if(os) shuffle(tk.begin(),tk.end(),rg); if((long)tk.size()>mt) tk.resize(mt); atomic<size_t> nx(0); auto t0=chrono::steady_clock::now(); vector<thread> th;
 for(int t=0;t<nt;t++) th.emplace_back([&]{ W w_; size_t u; while((u=nx++)<tk.size()){ auto k=tk[u]; const auto&I=items[k.q]; int sl[12]; sl[0]=k.a; sl[1]=k.b; sl[2]=k.c; int m=3; for(int i=0;i<12;i++) if(i!=k.a&&i!=k.b&&i!=k.c) sl[m++]=i; w_.reset(); long cnt=0; auto ev=[&]{ cnt++; double v=w_.run(I,sl,1e-13,3000,false); if(v==-2){ w_.reset(); v=w_.run(I,sl,1e-12,20000,false); if(v==-2){ unconv++; return; } } if(v>=target){ Rec r; r.k=v; r.mx=w_.mx/f-1; memcpy(r.it,sl,sizeof sl); r.pr=k.q; lock_guard<mutex> l(mu); found.push_back(r); } };
     int c[9]={0}; ev(); int i=0; int*A=sl+3; while(i<9){ if(c[i]<i){ if(i%2==0) swap(A[0],A[i]); else swap(A[c[i]],A[i]); ev(); c[i]++; i=0; } else { c[i]=0; i++; } } total+=cnt; if(u%66==65){ lock_guard<mutex> l(mu); printf("%s task %zu/%zu %.0fs total %ld found %zu\n",nm.c_str(),u+1,tk.size(),chrono::duration<double>(chrono::steady_clock::now()-t0).count(),(long)total,found.size()); fflush(stdout); } } });
 for(auto&t:th) t.join(); sort(found.begin(),found.end(),[](const Rec&a,const Rec&b){return a.k>b.k;}); printf("ENUM %s target %.9f tasks %zu patterns %ld unconverged %ld avg cycles %.1f found %zu time %.0fs\n",nm.c_str(),target,tk.size(),(long)total,(long)unconv,(double)cycles/total,found.size(),chrono::duration<double>(chrono::steady_clock::now()-t0).count());
 long fe=0; double mc=1e9; for(auto&r:found){ if(r.mx<=1e-7) fe++; else mc=min(mc,r.mx); } printf("ALLOWED %ld of %zu; smallest excess over the power limit %.3e\n",fe,found.size(),mc); int sh=0; vector<Rec> fa; for(auto&r:found) if(r.mx<=1e-7&&sh<12){ fa.push_back(r); sh++; } sh=0; for(auto&r:found) if(sh++<4) fa.push_back(r); found=fa;
 for(size_t i=0;i<found.size();i++){ printf("  %s k %.10f cap %.2e slots",found[i].mx<=1e-7?"allowed":"over",found[i].k,found[i].mx); int nd[N]; for(int s=0;s<12;s++) for(int a:items[found[i].pr][found[i].it[s]]) nd[a]=s; for(int a=0;a<n;a++) printf(" %d",nd[a]); printf("\n"); } }
