// exhaustive proof: is there an assignment (one value per group) with at most B conflicting pairs?  forward counting + smallest-domain branching
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int ng,nv,ne,grp[4096],gs[64][64],gn[64]; static unsigned char adj[2048][2048]; static int B; static long nodes; static int best,sol[64],bs[64];
static void rec(int left,int cost,int*cnt,int*as){ nodes++; if(cost>B) return; if(!left){ if(cost<best){best=cost;memcpy(bs,as,sizeof(int)*ng);B=cost-1;} return; }
  // lower bound: each open group pays at least its cheapest value's conflicts with assigned ones
  int lb=0,pick=-1,pn=1<<30; for(int g=0;g<ng;g++) if(as[g]<0){ int m=1<<30; for(int i=0;i<gn[g];i++){int c=cnt[gs[g][i]]; if(c<m)m=c;} lb+=m; if(cost+lb>B) return; }
  for(int g=0;g<ng;g++) if(as[g]<0){ int m=1<<30,k=0; for(int i=0;i<gn[g];i++){int c=cnt[gs[g][i]]; if(c<m)m=c;} for(int i=0;i<gn[g];i++) if(cost+lb-m+cnt[gs[g][i]]<=B) k++; if(k<pn){pn=k;pick=g;} }
  int g=pick; int*c2=malloc(sizeof(int)*nv);
  for(int t=0;t<=B-cost;t++) for(int i=0;i<gn[g];i++){ int v=gs[g][i]; if(cnt[v]!=t||cost+t>B) continue; memcpy(c2,cnt,sizeof(int)*nv); for(int w=0;w<nv;w++) c2[w]+=adj[v][w]; as[g]=v; rec(left-1,cost+t,c2,as); as[g]=-1; }
  free(c2); }
int main(int ac,char**av){ FILE*f=fopen(av[1],"r"); B=atoi(av[2]); if(fscanf(f,"%d%d%d",&ng,&nv,&ne)!=3) return 1; for(int g=0;g<ng;g++){ if(fscanf(f,"%d",&gn[g])!=1) return 1; for(int i=0;i<gn[g];i++) if(fscanf(f,"%d",&gs[g][i])!=1) return 1; } for(int e=0;e<ne;e++){int a,b; if(fscanf(f,"%d%d",&a,&b)!=2) return 1; adj[a][b]=adj[b][a]=1;}
  int*c=calloc(nv,sizeof(int)),as[64]; for(int i=0;i<64;i++)as[i]=-1; best=1<<30; int B0=B; rec(ng,0,c,as); if(best<1<<30){ printf("found cost %d nodes %ld :",best,nodes); for(int g=0;g<ng;g++) printf(" %d",bs[g]); puts(""); } else printf("no assignment with cost <= %d, nodes %ld\n",B0,nodes); return 0; }
