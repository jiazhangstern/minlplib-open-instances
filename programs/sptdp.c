// sptdp planfile threads : exact maximum of an integer-weighted cut by dynamic programming over a frontier of W slots
// plan: W nops ; ops: "I s k (t w)*k" introduce a node in slot s with edges to occupied slots t ; "F s" forget slot s (maximise). values int16, checked against overflow by the driver
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <dispatch/dispatch.h>
#define PAR(n,i,...) dispatch_apply(n,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t i) __VA_ARGS__)
int main(int c,char**v){ FILE*f=fopen(v[1],"r"); int W,m; if(!f||fscanf(f,"%d %d",&W,&m)!=2) return 1; size_t N=(size_t)1<<W; int16_t*a=calloc(N,2); if(!a) return 2; size_t CH=1<<14; if(W<15) CH=N; size_t nc=N/CH;
  for(int o=0;o<m;o++){ char op; int s; if(fscanf(f," %c %d",&op,&s)!=2) return 3; size_t b=(size_t)1<<s;
    if(op=='I'){ int k,t[8],w[8]; if(fscanf(f,"%d",&k)!=1||k>8) return 4; for(int i=0;i<k;i++) if(fscanf(f,"%d %d",t+i,w+i)!=2) return 5; int*T=t,*Wt=w; // entries with bit s set currently equal their partner (kept in step by F)
      PAR(nc,q,{ size_t B=q*CH; int16_t*x=a+B; for(int i=0;i<k;i++){ size_t tb=(size_t)1<<T[i]; int16_t w1=Wt[i]; for(size_t j=0;j<CH;j++){ size_t y=B+j; x[j]+=(int16_t)(-(int16_t)(((y>>s)^(y>>T[i]))&1))&w1; } (void)tb; } }); }
    else { if(b<CH) PAR(nc,q,{ int16_t*x=a+q*CH; for(size_t i=0;i<CH;i+=2*b) for(size_t j=i;j<i+b;j++){ int16_t u=x[j]>x[j+b]?x[j]:x[j+b]; x[j]=u; x[j+b]=u; } });
      else { size_t half=N/2/CH; PAR(half,q,{ size_t p=q*CH; size_t base=((p>>s)<<(s+1))|(p&(b-1)); int16_t*x=a+base,*z=x+b; for(size_t j=0;j<CH;j++){ int16_t u=x[j]>z[j]?x[j]:z[j]; x[j]=u; z[j]=u; } }); } } }
  int16_t lo=a[0],hi=a[0]; for(size_t i=1;i<N;i++){ if(a[i]<lo)lo=a[i]; if(a[i]>hi)hi=a[i]; } printf("CUT %d (all entries equal: %d)\n",hi,lo==hi); }
