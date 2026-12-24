// exact min of even spin polynomial: enumerate k conditioned core spins (one fixed by flip symmetry), DP over last W free spins
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>
#include <time.h>
#include <dispatch/dispatch.h>
typedef int32_t I; typedef struct{int c,k,i[4];} T;
static inline void wht(I*restrict a,int n){ size_t N=(size_t)1<<n; 
  size_t B=n<12?N:(size_t)1<<12;
  for(size_t b=0;b<N;b+=B){ I*x=a+b; for(size_t h=1;h<B;h<<=1) for(size_t i=0;i<B;i+=2*h) for(size_t j=i;j<i+h;j++){I u=x[j],v=x[j+h];x[j]=u+v;x[j+h]=u-v;} }
  for(size_t h=B;h<N;h<<=1) for(size_t i=0;i<N;i+=2*h) for(size_t j=i;j<i+h;j++){I u=a[j],v=a[j+h];a[j]=u+v;a[j+h]=u-v;} }
int main(int c,char**v){ FILE*f=fopen(v[1],"r"); int N,w,m; int k=atoi(v[2]); if(fscanf(f,"%d %d %d",&N,&w,&m)!=3)return 1; T*t=calloc(m,sizeof(T)); long K=0;
  for(int a=0;a<m;a++){ if(fscanf(f,"%d %d",&t[a].c,&t[a].k)!=2)return 1; for(int b=0;b<t[a].k;b++) if(fscanf(f,"%d",&t[a].i[b])!=1)return 1; if(!t[a].k)K=t[a].c; }
  int lo=N-1-w, hi=w; if(k>hi-lo+1){printf("core too small\n");return 1;} int s0=lo+(hi-lo+1-k)/2; // conditioned = s0..s0+k-1
  int F=N-k; 
  typedef struct{uint64_t cm; int j; uint32_t fm; int c;} R; R*r=malloc(m*sizeof(R)); int n=0,W=0;
  for(int a=0;a<m;a++) if(t[a].k){ R q={0,-1,0,t[a].c}; int p[4],np=0; for(int b=0;b<t[a].k;b++){int i=t[a].i[b]; if(i>=s0&&i<s0+k)q.cm|=1ULL<<(i-s0); else p[np++]=i<s0?i:i-k;} 
     if(np){ q.j=p[np-1]; if(q.j-p[0]>W)W=q.j-p[0]; for(int b=0;b<np-1;b++) q.fm|=1u<<(q.j-1-p[b]); } r[n++]=q; }
  // bucket by j
  int*st=calloc(F+2,sizeof(int)); R*o=malloc(n*sizeof(R)); int z=0; for(int j=-1;j<F;j++){ st[j+1]=z; for(int a=0;a<n;a++) if(r[a].j==j)o[z++]=r[a]; } st[F+1]=z;
  uint64_t runs=1ULL<<(k-1); int CH=runs>4096?4096:(int)runs; uint64_t per=runs/CH; __block _Atomic int best=2147483647; __block _Atomic long done=0; time_t t0=time(0);
  fprintf(stderr,"N=%d w=%d k=%d free=%d W=%d runs=%llu\n",N,w,k,F,W,runs);
  dispatch_apply(CH,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t ch){ size_t S=(size_t)1<<W; I*V=aligned_alloc(128,S*4),*U=aligned_alloc(128,S*4),*A=aligned_alloc(128,S*4); int lb=2147483647;
    for(uint64_t e=ch*per;e<(ch+1)*per;e++){ uint64_t x=e<<1; // conditioned spin 0 = +1
      long c0=0; for(int a=st[0];a<st[1];a++) c0+= __builtin_parityll(o[a].cm&x)?-o[a].c:o[a].c;
      V[0]=(I)c0; 
      for(int j=0;j<F;j++){ int q=j<W?j:W; size_t Q=(size_t)1<<q; memset(A,0,Q*4);
        for(int a=st[j+1];a<st[j+2];a++) A[o[a].fm]+= __builtin_parityll(o[a].cm&x)?-o[a].c:o[a].c;
        wht(A,q);
        if(j==F-1){ int b=2147483647; for(size_t s=0;s<Q;s++){ int y=V[s]-abs(A[s]); b=y<b?y:b; } if(b<lb)lb=b; }
        else if(j<W){ for(size_t s=0;s<Q;s++){ U[2*s]=V[s]+A[s]; U[2*s+1]=V[s]-A[s]; } I*y=V;V=U;U=y; }
        else { size_t H=Q>>1; for(size_t s=0;s<H;s++){ I a=V[s]+A[s],b=V[s+H]+A[s+H],cc=V[s]-A[s],d=V[s+H]-A[s+H]; U[2*s]=a<b?a:b; U[2*s+1]=cc<d?cc:d; } I*y=V;V=U;U=y; } } }
    int cur=best; while(lb<cur && !atomic_compare_exchange_weak(&best,&cur,lb)); long dn=++done; if(dn%(CH>64?CH/64:1)==0){fprintf(stderr,"%ld/%d best %ld  %lds\n",dn,CH,(long)best+K,(long)(time(0)-t0));}
    free(V);free(U);free(A); });
  printf("%s N=%d w=%d min=%ld time=%lds\n",v[1],N,w,(long)best+K,(long)(time(0)-t0)); }
