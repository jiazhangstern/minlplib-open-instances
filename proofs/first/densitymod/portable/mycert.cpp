// own evaluation of the node bound (long sums sorted, no fast-math): sum_i w*dist(x_i,[lo_i,hi_i]) >= sum_i min_t y_i t - max_rho y.B rho for |y|<=w
#include <vector>
#include <algorithm>
#include <cmath>
extern double W,F[105]; extern double Bt[384][112];
double certify(const double*y0,const signed char*sg,const signed char st[3][384]){
  static const int cap[3]={61,8,7}; static const double wt[3]={.75,.125,.125}; std::vector<double> y(105); double lb=0,mag=0;
  for(int i=0;i<105;i++){ double v=std::isfinite(y0[i])?y0[i]:0; y[i]=std::max(-W,std::min(W,v)); double lo=sg[i]>0?F[i]:-F[i],hi=sg[i]<0?-F[i]:F[i]; lb+=std::min(y[i]*lo,y[i]*hi); mag+=fabs(y[i]*F[i]); }
  std::vector<double> g(384); for(int p=0;p<384;p++) for(int i=0;i<105;i++){ g[p]+=y[i]*Bt[p][i]; mag+=fabs(y[i]*Bt[p][i])*61/384*4; }
  for(int q=0;q<3;q++){ std::vector<double> fr; int left=cap[q]; double s=0; for(int p=0;p<384;p++){ if(st[q][p]==1){ s+=g[p]; left--; } else if(st[q][p]==0) fr.push_back(std::max(0.,g[p])); } if(left<0) return 1e30; std::sort(fr.rbegin(),fr.rend()); for(int j=0;j<left&&j<(int)fr.size();j++) s+=fr[j]; lb-=wt[q]*s; }
  return lb-1e-11-1e-12*mag; }
