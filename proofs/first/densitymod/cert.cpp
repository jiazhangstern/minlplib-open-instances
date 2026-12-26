// Lower bound for a node from ANY multipliers y (105 numbers).  Compiled WITHOUT fast-math; no result of the LP code is trusted.
// misfit = w*sum_i |F_i-|x_i||, x = B rho, rho = .75a+.125b+.125c, a,b,c in [0,1]^384 with sums <=61, 8, 7 (hull of 53 atoms .75, one .875, seven 1).
// for |y_i|<=w: misfit >= sum_i min(y_i lo_i, y_i hi_i) - max_rho sum_p g_p rho_p, g = B^T y; [lo,hi] = [-F,F] (sign open), [F,F], [-F,-F].
#include <algorithm>
#include <cmath>
extern double W, F[105]; extern double Bt[384][112];   // Bt[p][i]=B[i][p]
static const int CNT[3]={61,8,7}; static const double WT[3]={.75,.125,.125};
double certify(const double*y0,const signed char*sg,const signed char st[3][384]){
  double y[112]={0},L=0; for(int i=0;i<105;i++){ double v=y0[i]; if(!(v<=W)) v=W; if(!(v>=-W)) v=-W; if(v!=v) v=0; y[i]=v; L+= sg[i]>0? v*F[i] : sg[i]<0? -v*F[i] : -fabs(v)*F[i]; }
  double g[384]; for(int p=0;p<384;p++){ double s=0; for(int i=0;i<112;i++) s+=y[i]*Bt[p][i]; g[p]=s; }
  for(int q=0;q<3;q++){ double v[384],S=0; int n=0,k=CNT[q]; for(int p=0;p<384;p++){ if(st[q][p]>0){ S+=g[p]; k--; } else if(st[q][p]==0&&g[p]>0) v[n++]=g[p]; } if(k<0) return 1e30; if(n>k){ std::nth_element(v,v+k,v+n,[](double a,double b){return a>b;}); n=k; } for(int j=0;j<n;j++) S+=v[j]; L-=WT[q]*S; }
  return L-1e-10;   // rounding: at most 105*61 products below .002 each, error far below 1e-10
}
