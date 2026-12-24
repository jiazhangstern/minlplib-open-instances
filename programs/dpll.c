// complete DPLL (unit propagation, most-constrained branching) with no learning; prints SAT + model or UNSAT + node count
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int nv,nc,cl[20000][3],len[20000],oc[2][512][4000],no[2][512],val[512],tr[512],tn; static long nodes; static int nt[20000],nf[20000];
static int set(int v,int b){ val[v]=b; tr[tn++]=v; int bad=0; for(int i=0;i<no[b][v];i++) nt[oc[b][v][i]]++; for(int i=0;i<no[1-b][v];i++){ int c=oc[1-b][v][i]; nf[c]++; if(!nt[c]&&nf[c]==len[c]) bad=1; } return !bad; }
static void undo(int to){ while(tn>to){ int v=tr[--tn],b=val[v]; for(int i=0;i<no[b][v];i++) nt[oc[b][v][i]]--; for(int i=0;i<no[1-b][v];i++) nf[oc[1-b][v][i]]--; val[v]=-1; } }
static int prop(void){ for(int ch=1;ch;){ ch=0; for(int c=0;c<nc;c++) if(!nt[c]&&nf[c]==len[c]-1){ for(int i=0;i<len[c];i++){ int l=cl[c][i],v=l>>1; if(val[v]<0){ if(!set(v,l&1)) return 0; ch=1; break; } } } } return 1; }
static int rec(void){ nodes++; int m=tn; if(!prop()) return 0; double s[512]; int bv=-1; memset(s,0,sizeof s); for(int c=0;c<nc;c++) if(!nt[c]) for(int i=0;i<len[c];i++){int v=cl[c][i]>>1; if(val[v]<0) s[v]+=len[c]-nf[c]==2?8:1;} for(int v=0;v<nv;v++) if(val[v]<0&&(bv<0||s[v]>s[bv])) bv=v; if(bv<0) return 1; (void)m;
  for(int b=0;b<2;b++){ int t=tn; if(set(bv,b)&&rec()) return 1; undo(t); } return 0; }
int main(int ac,char**av){ FILE*f=fopen(av[1],"r"); if(fscanf(f,"%d%d",&nv,&nc)!=2) return 1; for(int c=0;c<nc;c++){ if(fscanf(f,"%d",len+c)!=1) return 1; for(int i=0;i<len[c];i++){ if(fscanf(f,"%d",&cl[c][i])!=1) return 1; int l=cl[c][i]; oc[l&1][l>>1][no[l&1][l>>1]++]=c; } } for(int v=0;v<nv;v++) val[v]=-1; int r=rec(); printf("%s nodes %ld",r?"SAT":"UNSAT",nodes); if(r) for(int v=0;v<nv;v++) printf(" %d",val[v]); puts(""); return 0; }
