// exact ground state of a Chimera strip: R rows, w columns. bit=1 means spin -1. energies int32.  E = sum C v h + sum V v v' + sum H h h'
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define MIN(a,b) ((a)<(b)?(a):(b))
// C[R][w][4][4] (j vertical,k horizontal), V[R][w][4], H[R][w][4]; out v[R][w][4], h[R][w][4] in {+1,-1}
int solve(int R,int w,const int32_t*C,const int32_t*V,const int32_t*H,int8_t*vo,int8_t*ho,int32_t*Tst,int32_t*W0,int32_t*W1){
  int nb=4*w; size_t N=(size_t)1<<nb; int32_t *T=Tst;
  for(int r=0;r<R;r++){
    int32_t*U=Tst+(size_t)r*N;
    if(r){ memcpy(U,Tst+(size_t)(r-1)*N,N*4);
      for(int b=0;b<nb;b++){ int32_t J=V[((r-1)*w+b/4)*4+b%4]; size_t s=(size_t)1<<b;
        if(b<3){ for(size_t x=0;x<N;x+=2*s) for(size_t y=0;y<s;y++){ int32_t a=U[x+y],c=U[x+y+s]; int32_t p=MIN(a+J,c-J),q=MIN(a-J,c+J); U[x+y]=p; U[x+y+s]=q; } }
        else for(size_t x=0;x<N;x+=2*s){ int32_t*restrict A=U+x; int32_t*restrict B=U+x+s; for(size_t y=0;y<s;y++){ int32_t a=A[y],c=B[y]; int32_t p=MIN(a+J,c-J),q=MIN(a-J,c+J); A[y]=p; B[y]=q; } } }
    } else memset(U,0,N*4);
    for(int k=0;k<4;k++){ // chain k
      size_t n=1; W0[0]=0; W1[0]=0; int32_t f[16];
      for(int c=0;c<w;c++){
        for(int m=0;m<16;m++){ int32_t z=0; for(int j=0;j<4;j++){ int32_t J=C[((r*w+c)*4+j)*4+k]; z+=(m>>j&1)?-J:J; } f[m]=z; }
        int32_t q=c?H[(r*w+c-1)*4+k]:0;
        for(size_t y=0;y<n;y++){ int32_t a=W0[y],b=W1[y]; W0[y]=MIN(a+q,b-q); W1[y]=MIN(a-q,b+q); }
        if(c<w-1){ for(int m=15;m>=0;m--){ int32_t*restrict A=W0+m*n; int32_t*restrict B=W1+m*n; int32_t g=f[m]; for(size_t y=0;y<n;y++){ A[y]=W0[y]+g; B[y]=W1[y]-g; } } n*=16; }
        else for(int m=0;m<16;m++){ int32_t*restrict X=U+m*n; int32_t g=f[m]; for(size_t y=0;y<n;y++){ int32_t a=W0[y]+g,b=W1[y]-g; X[y]+=MIN(a,b); } }
      } }
  }
  T=Tst+(size_t)(R-1)*N; size_t st=0; for(size_t x=1;x<N;x++) if(T[x]<T[st]) st=x; int32_t E=T[st];
  for(int r=R-1;r>=0;r--){
    for(int b=0;b<nb;b++) vo[r*nb+b]=(st>>b&1)?-1:1;
    // horizontal chains
    for(int k=0;k<4;k++){ int32_t M[8][2]; int32_t f[8]; for(int c=0;c<w;c++){ f[c]=0; for(int j=0;j<4;j++) f[c]+=C[((r*w+c)*4+j)*4+k]*vo[(r*w+c)*4+j]; }
      M[0][0]=f[0]; M[0][1]=-f[0]; for(int c=1;c<w;c++){ int32_t q=H[(r*w+c-1)*4+k]; M[c][0]=MIN(M[c-1][0]+q,M[c-1][1]-q)+f[c]; M[c][1]=MIN(M[c-1][0]-q,M[c-1][1]+q)-f[c]; }
      int s=M[w-1][1]<M[w-1][0]; ho[(r*w+w-1)*4+k]=s?-1:1; for(int c=w-1;c>0;c--){ int32_t q=H[(r*w+c-1)*4+k]; int32_t a=M[c-1][0]+(s?-q:q),b=M[c-1][1]+(s?q:-q); s=b<a; ho[(r*w+c-1)*4+k]=s?-1:1; } }
    if(r){ int32_t*U=Tst+(size_t)(r-1)*N; size_t lo=(size_t)1<<(nb/2),hi=N/lo; int32_t La[1<<14],Lb[1<<14];
      for(size_t x=0;x<lo;x++){ int32_t z=0; for(int b=0;b<nb/2;b++){ int32_t J=V[((r-1)*w+b/4)*4+b%4]*vo[r*nb+b]; z+=(x>>b&1)?-J:J; } La[x]=z; }
      for(size_t x=0;x<hi;x++){ int32_t z=0; for(int b=nb/2;b<nb;b++){ int32_t J=V[((r-1)*w+b/4)*4+b%4]*vo[r*nb+b]; z+=(x>>(b-nb/2)&1)?-J:J; } Lb[x]=z; }
      int32_t best=INT32_MAX; size_t bs=0; for(size_t x=0;x<hi;x++){ int32_t*A=U+x*lo; int32_t m=INT32_MAX; for(size_t y=0;y<lo;y++){ int32_t z=A[y]+La[y]; m=MIN(m,z); } if(m+Lb[x]<best){ best=m+Lb[x]; for(size_t y=0;y<lo;y++) if(A[y]+La[y]==m){ bs=x*lo+y; break; } } }
      st=bs; }
  }
  return E; }
