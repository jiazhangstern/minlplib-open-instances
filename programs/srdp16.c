// exact DP for single-row layout: f(S)=min_{k in S} f(S\k)+l_k*cut(S\k, V\S). Layers by cardinality, colex ranks, meet in the middle at n/2.
// usage: srdp file threads   (n<=33 with ~10 GB)
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
typedef uint64_t u64; typedef int32_t i32;
static int n,T; static int c[64][64],l[64]; static u64 C[65][65];
typedef uint16_t u16; static u16 *cur,*prv; static int s; static u64 best=~0ULL; static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER; static u64 nextb; static int mode; static u64 bestmask; static int bestk;
static inline u64 unrank(u64 r,int k){ u64 m=0; for(int v=n-1;k>0;v--) if(C[v][k]<=r){ r-=C[v][k]; m|=1ULL<<v; k--; } return m; }
static inline u64 rnk(u64 m){ u64 r=0; int k=0; while(m){ int v=__builtin_ctzll(m); m&=m-1; r+=C[v][++k]; } return r; }
static void*work(void*a){ (void)a; u64 tot=C[n][s],B=1<<18; u64 lb=~0ULL,lm=0; int lk=0;
  for(;;){ u64 b=__sync_fetch_and_add(&nextb,B); if(b>=tot) break; u64 e=b+B<tot?b+B:tot; u64 m=unrank(b,s);
    for(u64 r=b;r<e;r++){
      int el[64]; int q=0; u64 t=m; while(t){ el[q++]=__builtin_ctzll(t); t&=t-1; }
      // deg[k in S] to S and to complement
      if(mode==0){
        // ranks of S\k from prefix/suffix sums: removing element at position i shifts later ones down by one
        u64 pre=0,suf[65]; suf[q]=0; for(int i=q-1;i>=0;i--) suf[i]=suf[i+1]+C[el[i]][i]; // element i placed at position i (1-based i) after removal
        i32 bv=INT32_MAX; int cutS=0; int in[64];
        for(int i=0;i<q;i++){ int d=0; for(int j=0;j<q;j++) d+=c[el[i]][el[j]]; in[i]=d; cutS+=c[el[i]][63]-d; } // c[.][63] = total degree
        for(int i=0;i<q;i++){ int k=el[i]; u64 rr=pre+suf[i+1]; // cut(S\k, V\S)=cut(S)-deg(k,V\S)
          i32 v=prv[rr]+l[k]*(cutS-(c[k][63]-in[i])); if(v<bv) bv=v; pre+=C[k][i+1]; }
        cur[r]=bv>65535?65535:bv;
      } else { // combine: S of size s, middle element k if n odd, rest R
        u64 full=(n==64?~0ULL:(1ULL<<n)-1),co=full&~m; int cutS=0; int toS[64];
        if(mode==1){ u64 rr=rnk(co); u64 v=(u64)prv[r]+prv[rr]; if(v<lb){lb=v;lm=m;lk=-1;} }
        else { u64 t2=co; while(t2){ int j=__builtin_ctzll(t2); t2&=t2-1; int d=0; for(int i=0;i<q;i++) d+=c[j][el[i]]; toS[j]=d; cutS+=d; }
          // rank of co\k
          int ce[64],p=0; t2=co; while(t2){ ce[p++]=__builtin_ctzll(t2); t2&=t2-1; } u64 suf[65],pre=0; suf[p]=0; for(int i=p-1;i>=0;i--) suf[i]=suf[i+1]+C[ce[i]][i];
          for(int i=0;i<p;i++){ int k=ce[i]; u64 rr=pre+suf[i+1]; u64 v=(u64)prv[r]+prv[rr]+(u64)l[k]*(cutS-toS[k]); if(v<lb){lb=v;lm=m;lk=k;} pre+=C[k][i+1]; } }
      }
      u64 x=m&-m,y=m+x; m=(((m^y)>>2)/x)|y;
    } }
  pthread_mutex_lock(&mu); if(lb<best){best=lb;bestmask=lm;bestk=lk;} pthread_mutex_unlock(&mu); return 0; }
static void par(void){ pthread_t t[64]; nextb=0; for(int i=0;i<T;i++) pthread_create(t+i,0,work,0); for(int i=0;i<T;i++) pthread_join(t[i],0); }
int main(int ac,char**av){ FILE*f=fopen(av[1],"r"); T=atoi(av[2]); if(fscanf(f,"%d",&n)!=1) return 1; for(int i=0;i<n;i++) if(fscanf(f,"%d",l+i)!=1) return 1; for(int i=0;i<n;i++){ int d=0; for(int j=0;j<n;j++){ if(fscanf(f,"%d",&c[i][j])!=1) return 1; d+=c[i][j]; } c[i][63]=d; }
  for(int i=0;i<=64;i++){ C[i][0]=1; for(int j=1;j<=64;j++) C[i][j]=i?C[i-1][j-1]+C[i-1][j]:0; }
  time_t t0=time(0); prv=malloc(4); prv[0]=0; int h=n/2;
  for(s=1;s<=h;s++){ cur=malloc(2*C[n][s]); if(!cur){puts("no memory");return 1;} mode=0; par(); free(prv); prv=cur; if(s>h-3){ printf("layer %d size %llu %lds\n",s,(unsigned long long)C[n][s],(long)(time(0)-t0)); fflush(stdout);} }
  s=h; mode=n%2?2:1; par(); printf("OPT %llu mask %llu mid %d %lds\n",(unsigned long long)best,(unsigned long long)bestmask,bestk,(long)(time(0)-t0)); return 0; }
