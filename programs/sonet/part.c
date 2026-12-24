// exact max inside-weight partition into feasible blocks: g[m] = max over feasible blocks B with lowbit(m) in B subset m of p(B)+g[m\B]
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <dispatch/dispatch.h>
static int n; static long d[32][32],p[32][32],D[32],cap; static const long NEG=-(1L<<60);
typedef struct{long b;uint32_t c;} Z; static long*g;
static void rec(uint32_t m,uint32_t s,uint32_t rest,long load,long v,Z*z){ long q=g[m^s]; if(q>NEG&&q+v>z->b){z->b=q+v;z->c=s;}
  while(rest){ int j=__builtin_ctz(rest); rest&=rest-1; long l=load+D[j],w=v; for(uint32_t t=s;t;t&=t-1){int i=__builtin_ctz(t);l-=d[i][j];w+=p[i][j];} if(l<=cap) rec(m,s|1u<<j,rest,l,w,z); } }
static Z best(uint32_t m){ Z z={NEG,0}; int r=__builtin_ctz(m); if(D[r]<=cap) rec(m,1u<<r,m&(m-1),D[r],0,&z); return z; }
int main(int c,char**v){ FILE*f=fopen(v[1],"r"); if(fscanf(f,"%d %ld",&n,&cap)!=2)return 1; for(int i=0;i<n;i++)for(int j=0;j<n;j++) if(fscanf(f,"%ld",&d[i][j])!=1)return 1; for(int i=0;i<n;i++)for(int j=0;j<n;j++) if(fscanf(f,"%ld",&p[i][j])!=1)return 1;
  for(int i=0;i<n;i++)for(int j=0;j<n;j++){D[i]+=d[i][j]; if(d[i][j]<0||d[i][j]!=d[j][i]||p[i][j]!=p[j][i])return 2;}
  uint32_t full=(uint32_t)((1UL<<n)-1); g=malloc(8UL<<n); g[0]=0;
  for(int r=n-1;r>=1;r--){ uint32_t cnt=1u<<(n-1-r); int C=cnt>1024?1024:cnt; uint32_t per=cnt/C; dispatch_apply(C,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t q){ for(uint32_t x=q*per;x<(q+1)*per;x++){ uint32_t m=(x<<(r+1))|1u<<r; g[m]=best(m).b; } }); }
  Z z=best(full); printf("best %ld\n",z.b); uint32_t m=full; while(m){ Z y=best(m); if(!y.c)break; for(int i=0;i<n;i++) if(y.c>>i&1)printf("%d ",i); printf("|"); m^=y.c; } printf("\n"); }
