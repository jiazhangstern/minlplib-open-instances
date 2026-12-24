/* Exhaustive: max |det| of a 6x6 0/1 matrix over all sets of 6 distinct nonzero rows. */
#include <stdio.h>
#include <stdlib.h>
/* minors by Laplace expansion: D[k][mask] = det of first k rows on column set mask */
static int D[7][64];
static void ext(int k,int row){ for(int m=0;m<64;m++) if(__builtin_popcount(m)==k){int s=0,pos=0;
  for(int c=0;c<6;c++) if(m>>c&1){ if(row>>c&1) s+=((k-1+pos)&1?-1:1)*D[k-1][m&~(1<<c)]; pos++;} D[k][m]=s;} }
int main(void){ long cnt=0; int best=0; D[0][0]=1;
 for(int a=1;a<64;a++){ext(1,a);for(int b=a+1;b<64;b++){ext(2,b);for(int c=b+1;c<64;c++){ext(3,c);
 for(int d=c+1;d<64;d++){ext(4,d);for(int e=d+1;e<64;e++){ext(5,e);for(int f=e+1;f<64;f++){ext(6,f);cnt++;
 int v=abs(D[6][63]); if(v>best)best=v;}}}}}}
 printf("hadamard_6: row sets checked %ld, max |det| = %d (listed primal 9, dual 25)\n",cnt,best); }
