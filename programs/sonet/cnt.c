// exact max-weight set partition: nodes n, block value val(S)=sum inside weights p, feasible iff load(S)<=cap, load(S)=sum_{i in S} D_i - sum_{pairs in S} d ; n blocks allowed
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
static int n; static long d[32][32],p[32][32],D[32],cap; typedef struct{uint32_t m;long v;}B; static B*bl[32]; static long nb[32],cb[32]; static long tot=0;
static void add(int r,uint32_t m,long v){ if(nb[r]==cb[r]){cb[r]=cb[r]?2*cb[r]:1024; bl[r]=realloc(bl[r],cb[r]*sizeof(B));} bl[r][nb[r]].m=m; bl[r][nb[r]++].v=v; tot++; }
static void rec(int r,uint32_t m,int last,long load,long v){ add(r,m,v); for(int j=last+1;j<n;j++){ long l=load+D[j],q=v; for(int i=r;i<=last;i++) if(m>>i&1){l-=d[i][j];q+=p[i][j];} if(l<=cap) rec(r,m|1u<<j,j,l,q); } }
int main(int c,char**v){ FILE*f=fopen(v[1],"r"); if(fscanf(f,"%d %ld",&n,&cap)!=2)return 1; for(int i=0;i<n;i++)for(int j=0;j<n;j++) if(fscanf(f,"%ld",&d[i][j])!=1)return 1; for(int i=0;i<n;i++)for(int j=0;j<n;j++) if(fscanf(f,"%ld",&p[i][j])!=1)return 1;
  for(int i=0;i<n;i++)for(int j=0;j<n;j++)D[i]+=d[i][j];
  for(int i=0;i<n;i++) if(D[i]<=cap) rec(i,1u<<i,i,D[i],0); 
  // monotone check: adding node j never decreases load since D_j >= sum of d to members (d>=0)
  printf("blocks %ld per0 %ld per5 %ld\n",tot,nb[0],nb[5]);return 0; size_t M=(size_t)1<<n; long NEG=-(1L<<60); long*g=malloc(M*8); uint32_t*ch=malloc(M*4); g[0]=0; // g[mask]=best partition of mask
  for(size_t m=1;m<M;m++){ int r=__builtin_ctz((unsigned)m); long b=NEG; uint32_t bc=0; for(long a=0;a<nb[r];a++){ uint32_t s=bl[r][a].m; if((s&~m)==0){ long z=g[m^s]; if(z>NEG){z+=bl[r][a].v; if(z>b){b=z;bc=s;}} } } g[m]=b; ch[m]=bc; }
  printf("blocks %ld best %ld\n",tot,g[M-1]); uint32_t m=(uint32_t)(M-1); while(m&&ch[m]){ for(int i=0;i<n;i++) if(ch[m]>>i&1)printf("%d ",i); printf("|"); m^=ch[m]; } printf("\n"); }
