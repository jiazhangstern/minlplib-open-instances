// B&B for min compliance c(b), b in {0,1}^E, sum b <= V.  Every prune uses D(u)=2f'u - max_b sum b_i u'K_i u with u explicit.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <thread>
#include <mutex>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstring>
using namespace std; int E,N,BW,V=75; vector<double> F; vector<vector<int>> dof; vector<vector<double>> Ke; vector<int> b0;
double UB,CUT; unsigned long long SEED=0; double RP=0; atomic<long> nodes(0),pruned(0),leaves(0),iters(0),sing(0),open_(0); mutex mu; condition_variable cv; vector<struct Node> *pool_; double bestc=1e99; vector<signed char> bestb; atomic<bool> stop_(false);
struct Node{ vector<signed char> s; vector<float> b; };   // s: -1 free,0,1
struct W{ vector<double> L,u,q; vector<pair<double,int>> o; W():L(N*(BW+1)),u(N),q(E){}
 bool solve(const vector<double>&b){ fill(L.begin(),L.end(),0.); for(int e=0;e<E;e++){ int k=dof[e].size(); for(int i=0;i<k;i++) for(int j=0;j<k;j++){ int r=dof[e][i],c=dof[e][j]; if(r>=c) L[r*(BW+1)+BW-(r-c)]+=b[e]*Ke[e][i*k+j]; } }
  for(int i=0;i<N;i++){ int lo=max(0,i-BW); double*Li=&L[i*(BW+1)+BW-i]; for(int j=lo;j<=i;j++){ double*Lj=&L[j*(BW+1)+BW-j]; int m=max(lo,j-BW); double s=Li[j]; for(int k=m;k<j;k++) s-=Li[k]*Lj[k]; if(j<i) Li[j]=s/Lj[j]; else { if(!(s>1e-14)) return false; Li[i]=sqrt(s);} } }
  for(int i=0;i<N;i++){ double*Li=&L[i*(BW+1)+BW-i]; double s=F[i]; for(int k=max(0,i-BW);k<i;k++) s-=Li[k]*u[k]; u[i]=s/Li[i]; }
  for(int i=N-1;i>=0;i--){ double*Li=&L[i*(BW+1)+BW-i]; u[i]/=Li[i]; double x=u[i]; for(int k=max(0,i-BW);k<i;k++) u[k]-=Li[k]*x; } return true; }
 double comp(){ double c=0; for(int i=0;i<N;i++) c+=F[i]*u[i]; return c; }
 void en(){ for(int e=0;e<E;e++){ int k=dof[e].size(); double s=0; for(int i=0;i<k;i++){ double r=0; for(int j=0;j<k;j++) r+=Ke[e][i*k+j]*u[dof[e][j]]; s+=r*u[dof[e][i]]; } q[e]=max(0.,s); } }
 // dual bound with optimal scaling of u; also returns threshold data for fixing
 double dual(const Node&n,double&sc,double&thin,double&thout,int&rem){ rem=V; double s1=0; o.clear(); for(int e=0;e<E;e++){ if(n.s[e]==1){ rem--; s1+=q[e]; } else if(n.s[e]<0) o.push_back({q[e],e}); }
  if(rem<0) return 1e99; int m=min<int>(rem,o.size()); if(m<(int)o.size()&&m>0) nth_element(o.begin(),o.begin()+m-1,o.end(),greater<pair<double,int>>()); double t=0; thin=1e99; for(int i=0;i<m;i++){ t+=o[i].first; thin=min(thin,o[i].first);} thout=0; for(size_t i=m;i<o.size();i++) thout=max(thout,o[i].first); double c=comp(),S=s1+t; sc=S>0?c/S:1; return c*c/S; }   // max_a 2ac - a^2 S
};
void process(W&w,Node&n,vector<Node>&out){ nodes++; vector<double> b(E),bn(E); const double eps=1e-7; int fixed1=0,nf=0; for(int e=0;e<E;e++){ if(n.s[e]==1) fixed1++; else if(n.s[e]<0) nf++; }
 if(fixed1>V){ pruned++; return; }
 if(fixed1==V||nf==0||fixed1+nf<=V){ // leaf: remaining set to 0 (or all free to 1, compliance is monotone)
  bool full=fixed1+nf<=V&&fixed1<V; for(int e=0;e<E;e++) b[e]=n.s[e]==1||(full&&n.s[e]<0)?1.:1e-9; leaves++; bool okl=w.solve(b); for(double ev=1e-8;!okl&&ev<2e-4;ev*=10){ sing++; for(int e=0;e<E;e++) if(b[e]<.5) b[e]=ev; okl=w.solve(b); } if(!okl){ lock_guard<mutex> g(mu); printf("UNRESOLVED LEAF\n"); } if(okl){ w.en(); double c=w.comp(); double S=0; for(int e=0;e<E;e++) if(b[e]>.5) S+=w.q[e]; double D=c*c/S; if(D<CUT){ lock_guard<mutex> g(mu); printf("LEAF below cut: c %.9f D %.9f\n",c,D); for(int e=0;e<E;e++) printf("%d",b[e]>.5); printf("\n"); fflush(stdout); if(c<bestc){ bestc=c; bestb.assign(E,0); for(int e=0;e<E;e++) bestb[e]=b[e]>.5; } } } return; }
 auto lohi=[&](int e,double&l,double&h){ l=n.s[e]==1?1.:eps; h=n.s[e]==0?eps:1.; };
 auto proj=[&](vector<double>&x){ // scale free part to meet the budget
  double lo=0,hi=1e3; for(int it=0;it<60;it++){ double m=(lo+hi)/2,s=0; for(int e=0;e<E;e++){ if(n.s[e]>=0) s+=n.s[e]; else s+=min(1.,max(eps,x[e]*m)); } if(s>V) hi=m; else lo=m; } for(int e=0;e<E;e++){ if(n.s[e]>=0) x[e]=n.s[e]?1.:eps; else x[e]=min(1.,max(eps,x[e]*lo)); } };
 for(int e=0;e<E;e++) b[e]=max(1e-3,(double)n.b[e]); proj(b); double bestD=-1e99; bool br=false; int it=0; double ex=.5;
 double cprev=1e99;
 for(;it<200;it++){ iters++; if(!w.solve(b)){ fprintf(stderr,"singular\n"); break; } w.en(); double sc,ti,to; int rem; double D=w.dual(n,sc,ti,to,rem); double c=w.comp(); if(D>bestD) bestD=D; if(D>=CUT){ pruned++; return; }
  // reduced-cost fixing with this u: forcing free e (inside top set) to 0 replaces q_e by best outside; forcing outside e to 1 replaces smallest inside
  double a=sc; bool fx=false; double slack=CUT-(2*a*c-a*a*(c/sc)); if(it>=2&&slack>0){ for(auto&p:w.o){ int e=p.second; if(n.s[e]>=0) continue; bool in=p.first>ti||(p.first==ti); if(in&&p.first>=to&&a*a*(p.first-to)>=slack){ n.s[e]=1; fx=true; } else if(p.first<ti&&a*a*(ti-p.first)>=slack){ n.s[e]=0; fx=true; } } }
  if(fx){ int f1=0,f0=0; for(int e=0;e<E;e++){ f1+=n.s[e]==1; f0+=n.s[e]<0; } if(f1>V){ pruned++; return; } if(f1==V||f0==0||f1+f0<=V){ for(int e=0;e<E;e++) n.b[e]=b[e]; process(w,n,out); nodes--; return; } proj(b); continue; }
  if(c<CUT*(1-1e-4)&&it>=6&&(cprev-c)<.02*(CUT-c)){ br=true; break; } if(c-D<1e-7*c){ br=true; break; } cprev=c;
  for(int e=0;e<E;e++) if(n.s[e]<0) b[e]*=pow(max(1e-12,w.q[e])/max(1e-12,(c/V)),ex); proj(b); }
 // branch on the element whose rounding hurts most: score by fractionality times energy
 int be=-1; double bs=-1; for(int e=0;e<E;e++) if(n.s[e]<0){ double x=b[e],s=min(x,1-x)*x*w.q[e]+1e-9*min(x,1-x); double g=x*(1/max(x,1e-3)-1)*w.q[e]*x*1.0; s=min(x,1-x)*(g+1e-6); s*=1+RP*((((unsigned long long)(e+1)*2654435761ULL*(SEED+7)+nodes.load()*40503ULL)%1000)/1000.); if(s>bs){ bs=s; be=e; } }
 for(int vv=0;vv<2;vv++){ int v=SEED%2?1-vv:vv; Node c; c.s=n.s; c.s[be]=v; c.b.assign(b.begin(),b.end()); out.push_back(move(c)); } }
void worker(vector<Node>*pool,int*idle,int T){ W w; vector<Node> loc; while(true){ if(loc.empty()){ unique_lock<mutex> g(mu); (*idle)++; while(pool->empty()){ if(*idle==T||stop_){ cv.notify_all(); return; } cv.wait_for(g,chrono::milliseconds(20)); } (*idle)--; loc.push_back(move(pool->back())); pool->pop_back(); }
  Node n=move(loc.back()); loc.pop_back(); process(w,n,loc); if(stop_){ lock_guard<mutex> g(mu); open_+=loc.size(); (*idle)++; return; }
  if(loc.size()>1&&*idle>0){ lock_guard<mutex> g(mu); if(pool->size()<(size_t)2*T){ pool->push_back(move(loc.front())); loc.erase(loc.begin()); cv.notify_one(); } } } }
int main(int ac,char**av){ CUT=atof(av[1]); double tl=atof(av[2]); int T=atoi(av[3]); if(ac>4){ SEED=atoll(av[4]); RP=.5; } FILE*f=fopen("work/zr.txt","r"); if(fscanf(f,"%d %d %d",&E,&N,&BW)!=3) return 1; F.resize(N); for(auto&x:F) if(fscanf(f,"%lf",&x)!=1) return 1; dof.resize(E); Ke.resize(E); for(int e=0;e<E;e++){ int k; if(fscanf(f,"%d",&k)!=1) return 1; dof[e].resize(k); for(auto&x:dof[e]) if(fscanf(f,"%d",&x)!=1) return 1; Ke[e].resize(k*k); for(auto&x:Ke[e]) if(fscanf(f,"%lf",&x)!=1) return 1; } b0.resize(E); for(auto&x:b0) if(fscanf(f,"%d",&x)!=1) return 1;
 vector<Node> pool; Node r; r.s.assign(E,-1); r.b.assign(E,.75f); pool.push_back(r); int idle=0; auto t0=chrono::steady_clock::now(); vector<thread> th; for(int i=0;i<T;i++) th.emplace_back(worker,&pool,&idle,T); 
 double el=0; while(true){ this_thread::sleep_for(chrono::milliseconds(200)); el=chrono::duration<double>(chrono::steady_clock::now()-t0).count(); { lock_guard<mutex> g(mu); if(idle==T&&pool.empty()) break; } if(el>tl){ stop_=true; break; } } cv.notify_all(); for(auto&t:th) t.join();
 printf("%s cut %.6f nodes %ld pruned %ld leaves %ld iterations %ld best leaf %.9f singular retries %ld %.0fs\n",stop_?"TIMEOUT":"COMPLETE",CUT,(long)nodes,(long)pruned,(long)leaves,(long)iters,bestc,(long)sing,el); }
