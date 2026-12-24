#include "anncum_gen.h"
int main(){ I*v=malloc((NV+1)*sizeof(I)); int s=eval(XL,XL,v); printf("point %d obj %.10f lagr %.10f\n",s,v[OB].c,v[NV].c);
 for(double w=1;w>1e-3;w/=2){double a[5],b[5]; for(int i=0;i<5;i++){double h=w*(HI[i]-LO[i])/2; a[i]=fmax(LO[i],XL[i]-h); b[i]=fmin(HI[i],XL[i]+h);} s=eval(a,b,v); printf("w %.5f status %d obj >= %.4f  lagr >= %.4f\n",w,s,v[OB].l,v[NV].l);}
 clock_t t=clock(); double a[5],b[5]; for(int i=0;i<5;i++){a[i]=XL[i]-1e-4;b[i]=XL[i]+1e-4;} double z=0; for(int k=0;k<2000;k++){a[0]+=1e-9;eval(a,b,v);z+=v[OB].l;} printf("%.1f us per box %g\n",(clock()-t)*1e6/CLOCKS_PER_SEC/2000,z); return 0;}
