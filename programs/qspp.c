// enumerate every source-sink path of an acyclic digraph with exact integer quadratic cost.  Input: nv ns; arcs tail head lin; then symmetric pair costs
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
static int nn,na,S,Tn,*t,*h; static long *Q; static long *lin; static long best=LONG_MAX,np; static int out[4096][8],od[4096]; static int path[4096],bp[4096],bl; static long *acc[256];
// acc[d][a] = lin[a] + sum of pair costs between a and the arcs chosen so far
static int B; static void rec(int v,int d,long c){ if(B&&c>=best) return; if(v==Tn){ np++; if(c<best){best=c;bl=d;memcpy(bp,path,sizeof(int)*d);} return; }
  for(int i=0;i<od[v];i++){ int a=out[v][i]; long c2=c+acc[d][a]; if(B&&c2>=best) continue; const long*q=Q+(long)a*na; long*x=acc[d],*y=acc[d+1]; for(int j=0;j<na;j++) y[j]=x[j]+q[j]; path[d]=a; rec(h[a],d+1,c2); } }
int main(int ac,char**av){ FILE*f=fopen(av[1],"r"); B=atoi(av[2]); if(fscanf(f,"%d%d%d%d",&nn,&na,&S,&Tn)!=4) return 1; t=malloc(4*na);h=malloc(4*na);lin=malloc(8*na);Q=calloc((long)na*na,8); for(int i=0;i<na;i++){ if(fscanf(f,"%d%d%ld",t+i,h+i,lin+i)!=3) return 1; out[t[i]][od[t[i]]++]=i; } int a,b; long w; while(fscanf(f,"%d%d%ld",&a,&b,&w)==3){ Q[(long)a*na+b]+=w; Q[(long)b*na+a]+=w; }
  for(int d=0;d<256;d++) acc[d]=malloc(8*na); memcpy(acc[0],lin,8*na); rec(S,0,0); printf("min %ld paths %ld len %d :",best,np,bl); for(int i=0;i<bl;i++) printf(" %d",bp[i]); puts(""); return 0; }
