// exact min of an even spin polynomial with bandwidth w: DP over last w spins, spin-flip reduced to 2^(w-1) states
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <dispatch/dispatch.h>
typedef int32_t I; typedef struct{int c,k,i[4];} T;
#define PAR(n,i,...) dispatch_apply(n,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t i) __VA_ARGS__)
static void wht(I*a,int n){ size_t N=(size_t)1<<n; int lo=n<14?n:14; size_t B=(size_t)1<<lo;
  PAR(N>>lo,b,{ I*x=a+(b<<lo); for(size_t h=1;h<B;h<<=1) for(size_t i=0;i<B;i+=2*h) for(size_t j=i;j<i+h;j++){I u=x[j],v=x[j+h];x[j]=u+v;x[j+h]=u-v;} });
  for(int s=lo;s<n;s++){ size_t h=(size_t)1<<s, C=(size_t)1<<13; size_t nb=N>>14;
    PAR(nb,q,{ size_t p=q<<13; size_t base=((p>>s)<<(s+1))|(p&(h-1)); for(size_t j=base;j<base+C;j++){I u=a[j],v=a[j+h];a[j]=u+v;a[j+h]=u-v;} }); } }
int main(int c,char**v){ FILE*f=fopen(v[1],"r"); int N,w,m; if(fscanf(f,"%d %d %d",&N,&w,&m)!=3)return 1; T*t=calloc(m,sizeof(T)); long K=0;
  for(int a=0;a<m;a++){ if(fscanf(f,"%d %d",&t[a].c,&t[a].k)!=2)return 1; for(int b=0;b<t[a].k;b++) if(fscanf(f,"%d",&t[a].i[b])!=1)return 1; if(!t[a].k)K=t[a].c; }
  int r=w-1; size_t S=(size_t)1<<r, M=S*2-1; I*V=calloc(S,sizeof(I)),*U=malloc(S*sizeof(I)),*A=malloc(S*sizeof(I)); int64_t*prev=0; int np=0;
  for(int j=0;j<N;j++){ // monomials with max index j; others at offset p=j-1-idx in 0..w-1; restrict spin p=0 to +1; mask over p-1
    int64_t*cur=malloc(sizeof(int64_t)*2*(m+1)); int nc=0;
    for(int a=0;a<m;a++) if(t[a].k && t[a].i[t[a].k-1]==j){ int64_t k=0; for(int b=0;b<t[a].k-1;b++){int p=j-1-t[a].i[b]; if(p>0)k|=1LL<<(p-1);} cur[2*nc]=k;cur[2*nc+1]=t[a].c;nc++; }
    int same= prev && nc==np && !memcmp(prev,cur,sizeof(int64_t)*2*nc);
    if(!same){ memset(A,0,S*sizeof(I)); for(int a=0;a<nc;a++)A[cur[2*a]]+=(I)cur[2*a+1]; wht(A,r);} free(prev);prev=cur;np=nc;
    // new spin s_j=+1 (reduced). rest = spins p=0..w-2 (w-1=r bits); dropped bit t at p=w-1
    size_t C=(size_t)1<<(r>16?r-10:r>6?r-6:0), nb=S/C;
    PAR(nb,q,{ for(size_t x=q*C;x<(q+1)*C;x++){ size_t s0=x, s1=x|S; I b;
        if(x&1){ size_t a0=(~s0&M)>>1,a1=(~s1&M)>>1; I p=V[a0]-A[a0],z=V[a1]-A[a1]; b=p<z?p:z; }
        else { size_t a0=s0>>1,a1=s1>>1; I p=V[a0]+A[a0],z=V[a1]+A[a1]; b=p<z?p:z; } U[x]=b; } });
    I*z=V;V=U;U=z; }
  I best=V[0]; for(size_t x=1;x<S;x++) if(V[x]<best)best=V[x];
  printf("%s N=%d w=%d min=%ld\n",v[1],N,w,(long)best+K); }
