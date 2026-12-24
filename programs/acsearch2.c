// acsearch certfile threads : exhaustive search over all spin vectors (first spin of the order fixed to +1 by global flip) for f(s) <= UB, pruned by the level certificates
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <time.h>
#define BT 64
typedef struct{ int m,n; double g; int np; int *pa,*pb; int nq; int *x,*y; float*c; int nl; int*lx; float*lc; } Cert; // v = g + sum c*z[x]*z[y] + sum lc*z[lx], z = pair products
int N,UB,nf,nL,O[64]; Cert C[64]; int nt; long K; int fk[40000],fi[40000][4],fc[40000]; int nmon=0;
int pid[64][64],PA[2100],PB[2100],NP=0; // pair numbering
long cnt[64],kept[64],found=0,leaves=0; long bestv=1L<<40; signed char bests[64]; pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER; volatile long nextp=0; long NPRE; int L0;
static void ev(const Cert*c,float s[][BT],int B,double*out){ static __thread float z[2100][BT]; for(int p=0;p<c->np;p++){ float*r=z[p],*a=s[c->pa[p]],*b=s[c->pb[p]]; for(int k=0;k<BT;k++) r[k]=a[k]*b[k]; }
  double acc[BT]; for(int k=0;k<BT;k++) acc[k]=c->g; int q=0; while(q<c->nq){ float v[BT]={0}; int e=q+64<c->nq?q+64:c->nq; for(;q<e;q++){ float*a=z[c->x[q]],*b=z[c->y[q]],w=c->c[q]; for(int k=0;k<BT;k++) v[k]+=w*a[k]*b[k]; } for(int k=0;k<BT;k++) acc[k]+=v[k]; }
  float v[BT]={0}; for(q=0;q<c->nl;q++){ float*a=z[c->lx[q]],w=c->lc[q]; for(int k=0;k<BT;k++) v[k]+=w*a[k]; } for(int k=0;k<BT;k++) out[k]=acc[k]+v[k]; }
static long fval(const signed char*s){ long v=K; for(int i=0;i<nmon;i++){ int p=1; for(int j=0;j<fk[i];j++) p*=s[fi[i][j]]; v+=(long)fc[i]*p; } return v; }
typedef struct{ long cnt[64],kept[64],leaves,found; } St; typedef unsigned long long U; // bit i set = spin i is -1
#define CH 256
static void leaf(U u,St*st){ int m0=C[nL-1].m,r=N-m0; signed char s[64]; for(long x=0;x<(1L<<r);x++){ U w=u; for(int j=0;j<r;j++) if(x>>j&1) w|=1ULL<<O[m0+j]; for(int i=0;i<N;i++) s[i]=(w>>i&1)?-1:1; st->leaves++; long v=fval(s); if(v<=UB){ st->found++; pthread_mutex_lock(&mu); if(v<bestv){ bestv=v; memcpy(bests,s,64); } pthread_mutex_unlock(&mu); } } }
static FILE*DF=0; static long ndump=0,nwrit=0,SK=1;
static void rec(const U*in,long n,int l,St*st){ if(l==nL&&DF){ pthread_mutex_lock(&mu); if(SK==1){ fwrite(in,8,n,DF); nwrit+=n; } else for(long i=0;i<n;i++) if(((in[i]*0x9E3779B97F4A7C15ULL)>>20)%SK==0){ fwrite(in+i,8,1,DF); nwrit++; } ndump+=n; pthread_mutex_unlock(&mu); return; } if(l==nL){ for(long i=0;i<n;i++) leaf(in[i],st); return; }
  int m0=l?C[l-1].m:L0,m1=C[l].m,r=m1-m0; long X=1L<<r; long cap=CH*X; U*ch=malloc(8*cap),*ou=malloc(8*cap); float S[64][BT]; double v[BT];
  for(long p=0;p<n;p+=CH){ long e=p+CH<n?p+CH:n,k=0,o=0; for(long i=p;i<e;i++) for(long x=0;x<X;x++){ U w=in[i]; for(int j=0;j<r;j++) if(x>>j&1) w|=1ULL<<O[m0+j]; ch[k++]=w; }
    for(long q=0;q<k;q+=BT){ int B=k-q<BT?k-q:BT; for(int i=0;i<m1;i++) for(int h=0;h<BT;h++) S[O[i]][h]=(h<B&&(ch[q+h]>>O[i]&1))?-1.f:1.f; ev(&C[l],S,B,v); for(int h=0;h<B;h++) if(!(v[h]>UB+.5)) ou[o++]=ch[q+h]; }
    st->cnt[l]+=k; st->kept[l]+=o; if(o) rec(ou,o,l+1,st); }
  free(ch); free(ou); }
// symmetries of f: s->-s, s_i->(-1)^i s_i, mirror. The first two fix O[0],O[1] (neighbours) to +1; mirror (then renormalised) keeps the smaller of the two prefixes
static U norm(U u,U mask){ if(u>>O[0]&1) u^=mask; if(u>>O[1]&1){ U alt=0; for(int i=0;i<N;i++) if((i^O[0])&1) alt|=1ULL<<i; u^=alt&mask; } return u; }
static U mir(U u){ U r=0; for(int i=0;i<N;i++) if(u>>i&1) r|=1ULL<<(N-1-i); return r; }
static void*work(void*a){ St st; memset(&st,0,sizeof st); U mask=0; for(int j=0;j<L0;j++) mask|=1ULL<<O[j]; while(1){ long p=__sync_fetch_and_add(&nextp,1); if(p>=NPRE) break; U u=0; for(int j=2;j<L0;j++) if(p>>(j-2)&1) u|=1ULL<<O[j]; if(norm(mir(u),mask)<u) continue; rec(&u,1,0,&st); }
  pthread_mutex_lock(&mu); for(int i=0;i<64;i++){ cnt[i]+=st.cnt[i]; kept[i]+=st.kept[i]; } leaves+=st.leaves; found+=st.found; pthread_mutex_unlock(&mu); return 0; }
int main(int ac,char**av){ FILE*f=fopen(av[1],"r"); if(!f){ puts("no certificate file"); return 9; } nt=atoi(av[2]); int T; if(fscanf(f,"%d %d %d %d",&N,&UB,&T,&nL)!=4) return 1; for(int i=0;i<N;i++) if(fscanf(f,"%d",O+i)!=1) return 1;
  for(int i=0;i<T;i++){ int k,c; if(fscanf(f,"%d %d",&k,&c)!=2) return 1; if(!k){ K=c; continue; } fk[nmon]=k; fc[nmon]=c; for(int j=0;j<k;j++) if(fscanf(f,"%d",&fi[nmon][j])!=1) return 1; nmon++; }
  for(int l=0;l<nL;l++){ Cert*c=C+l; int n; if(fscanf(f,"%d %lf %d",&c->m,&c->g,&n)!=3) return 1; c->pa=malloc(4*2100);c->pb=malloc(4*2100);c->x=malloc(4*n+4);c->y=malloc(4*n+4);c->c=malloc(4*n+4);c->lx=malloc(4*n+4);c->lc=malloc(4*n+4); int id[64][64]; memset(id,-1,sizeof id);
    for(int i=0;i<n;i++){ int k,t[4]; double v; if(fscanf(f,"%d %lf",&k,&v)!=2) return 1; for(int j=0;j<k;j++) if(fscanf(f,"%d",t+j)!=1) return 1;
      int e[2]; for(int h=0;h<k/2;h++){ int a=t[2*h],b=t[2*h+1]; if(id[a][b]<0){ id[a][b]=c->np; c->pa[c->np]=a; c->pb[c->np++]=b; } e[h]=id[a][b]; } if(k==4){ c->x[c->nq]=e[0]; c->y[c->nq]=e[1]; c->c[c->nq++]=v; } else if(k==2){ c->lx[c->nl]=e[0]; c->lc[c->nl++]=v; } else return 2; } }
  if(ac>4){ int ml=atoi(av[3]); while(nL>1&&C[nL-1].m>ml) nL--; DF=fopen(av[4],"wb"); if(!DF) return 6; if(ac>5) SK=atol(av[5]); } L0=C[0].m-6; if(abs(O[0]-O[1])!=1) return 3; for(int j=0;j<L0;j++){ int ok=0; for(int i=0;i<L0;i++) ok|=O[i]==N-1-O[j]; if(!ok) return 4; } for(int i=0;i<nmon;i++){ int p=0; for(int j=0;j<fk[i];j++) p+=fi[i][j]; if((p&1)||(fk[i]&1)) return 5; } NPRE=1L<<(L0-2); time_t t0=time(0); pthread_t th[64]; for(int i=0;i<nt;i++) pthread_create(th+i,0,work,0); while(0){ sleep(60); long p=nextp; fprintf(stderr,"  %.3f%% %lds\n",100.*p/NPRE,(long)(time(0)-t0)); if(p>=NPRE) break; } for(int i=0;i<nt;i++) pthread_join(th[i],0);
  for(int l=0;l<nL;l++) printf("  level %d tested %ld kept %ld\n",C[l].m,cnt[l],kept[l]); if(DF){ fclose(DF); printf("COLLECTED N %d level %d survivors %ld written %ld, %lds\n",N,C[nL-1].m,ndump,nwrit,(long)(time(0)-t0)); return 0; } printf("RESULT N %d complete search: vectors with value <= %d (up to symmetry): %ld, best value %ld, leaves %ld, %lds\n",N,UB,found,found?bestv:0L,leaves,(long)(time(0)-t0)); if(found){ for(int i=0;i<N;i++) putchar(bests[i]>0?'+':'-'); puts(""); } }
