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
 // uniqueness test: random patterns, several random starts
 long np=mt; long diff=0,nc=0; double worst=0,kmin=9,kmax=0; double rate=0; for(long u=0;u<np;u++){ int q=rg()%3; const auto&I=items[q]; int sl[12]; for(int i=0;i<12;i++) sl[i]=i; shuffle(sl,sl+12,rg); double k0=-1; double x0[N]; for(int st=0;st<6;st++){ W w_; w_.reset(); uniform_real_distribution<double> U(0,1); if(st) for(int i=0;i<n;i++) w_.K1[i]=st<3?.12+U(rg)*(Kf-.12):(st==3?.3:(i%2?Kf:.5)); if(st) for(int t=0;t<T;t++) for(int i=0;i<n;i++) w_.R[t][i]=pow(U(rg),3)+1e-3; double k=w_.run(I,sl,1e-13,50000,true); if(k<0){ nc++; continue; } if(k0<0){ k0=k; memcpy(x0,w_.K1,sizeof x0); } double d=fabs(k-k0); for(int i=0;i<n;i++) d=max(d,fabs(x0[i]-w_.K1[i])); worst=max(worst,d); if(d>1e-9){ diff++; printf("  DIFFERENT equilibrium: pattern %ld start %d k %.12f vs %.12f state distance %.2e\n",u,st,k,k0,d); } kmin=min(kmin,k); kmax=max(kmax,k); } }
 printf("UNIQ %s patterns %ld x 6 starts: different %ld unconverged %ld largest state difference %.1e k range %.5f..%.5f\n",nm.c_str(),np,diff,nc,worst,kmin,kmax); }
