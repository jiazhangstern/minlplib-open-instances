# recorded: saa_2
cd . && cat > saa2.c <<'EOF'
/* no w in simplex (5 assets) with >=180 of 200 scenarios F_s(w)=sum_j (q_j-t) D_js(w) <= 100 and >=180 of 200 with ln G_1s(w) >= 0, for fixed t.
   ln(1+a.w) is concave => tangent upper bound; D_js=exp(-sum ln) convex => tangent lower bound of F_s, minimised exactly over box /\ simplex. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#define S 200
#define K 10
#define W 13
#define A 5
static double a[S][K][W][A],q[K],t; static int need;
static double minlin(const double*g,const double*l,const double*u){ int o[A]; for(int i=0;i<A;i++)o[i]=i; for(int i=0;i<A;i++)for(int j=i+1;j<A;j++)if(g[o[j]]<g[o[i]]){int x=o[i];o[i]=o[j];o[j]=x;} double r=1,v=0; for(int i=0;i<A;i++){r-=l[i];v+=g[i]*l[i];} for(int i=0;i<A&&r>0;i++){double d=u[o[i]]-l[o[i]]; if(d>r)d=r; v+=g[o[i]]*d; r-=d;} return v; }
static void ev(int s,const double*w,double*F,double*g,double*L1,double*g1){ double L=0,gl[A]={0}; *F=0; for(int i=0;i<A;i++)g[i]=0; for(int j=0;j<K;j++){ for(int k=0;k<W;k++){ const double*c=a[s][j][k]; double x=1; for(int i=0;i<A;i++)x+=c[i]*w[i]; L+=log(x); for(int i=0;i<A;i++)gl[i]+=c[i]/x; } if(j==0){*L1=L;memcpy(g1,gl,sizeof gl);} double D=(q[j]-t)*exp(-L); *F+=D; for(int i=0;i<A;i++)g[i]-=D*gl[i]; } }
typedef struct{double l[A],u[A];int dep;}box; static box*st; static long top,cap,cnt,cmax; static int busy,fail; static double wm=9; static pthread_mutex_t mx=PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv=PTHREAD_COND_INITIALIZER;
static int tight(box*b){ double sl=0,su=0; for(int i=0;i<A;i++){sl+=b->l[i];su+=b->u[i];} if(sl>1+1e-12||su<1-1e-12) return 0; for(int i=0;i<A;i++){ double u=1-(sl-b->l[i])+1e-15,l=1-(su-b->u[i])-1e-15; if(u<b->u[i])b->u[i]=u; if(l>b->l[i])b->l[i]=l; } return 1; }
static int prune(const box*b,int*br){ double c[A],z=0; for(int i=0;i<A;i++){c[i]=.5*(b->l[i]+b->u[i]);z+=c[i];} /* project centre to sum 1 inside the box */ double d=1-z; for(int i=0;i<A;i++){ double r=d>0?b->u[i]-c[i]:c[i]-b->l[i],tot=0; for(int k=0;k<A;k++)tot+=d>0?b->u[k]-.5*(b->l[k]+b->u[k]):.5*(b->l[k]+b->u[k])-b->l[k]; if(tot>0)c[i]+=d*r/tot; }
  int n1=0,n2=0; double sc[A]={0}; for(int s=0;s<S;s++){ double F,g[A],L,h[A]; ev(s,c,&F,g,&L,h); double gc=0,hc=0; for(int i=0;i<A;i++){gc+=g[i]*c[i];hc-=h[i]*c[i];h[i]=-h[i];} double lo=F-gc+minlin(g,b->l,b->u); if(lo>100+1e-7) n1++; double l2=-L-hc+minlin(h,b->l,b->u); if(l2>1e-9) n2++; double m=0; for(int i=0;i<A;i++)m+=g[i]/A; if(fabs(F-100)<fabs(lo-F)*2) for(int i=0;i<A;i++)sc[i]+=fabs(g[i]-m)*(b->u[i]-b->l[i]); }
  int k=0; double w=-1; for(int i=0;i<A;i++){ double v=(sc[i]+1e-9)*(b->u[i]-b->l[i]>0); v=v+1e-3*(b->u[i]-b->l[i]); if(v>w){w=v;k=i;} } *br=k; return n1>S-need||n2>S-need; }
static void*work(void*_){ pthread_mutex_lock(&mx); for(;;){ while(!top&&busy&&!fail)pthread_cond_wait(&cv,&mx); if(fail||(!top&&!busy)){pthread_cond_broadcast(&cv);break;} box b=st[--top]; busy++; cnt++; if(cnt%100000==0)fprintf(stderr,"boxes %ld stack %ld depth %d\n",cnt,top,b.dep); pthread_mutex_unlock(&mx); int k,p=!tight(&b)||prune(&b,&k); pthread_mutex_lock(&mx); if(!p){ double w=b.u[k]-b.l[k]; if(w<wm)wm=w; if(w<1e-9||cnt>cmax)fail=1; else{ if(top+2>cap){cap*=2;st=realloc(st,cap*sizeof(box));} double m=.5*(b.l[k]+b.u[k]); box c=b; c.dep++; c.u[k]=m; st[top++]=c; c=b;c.dep++; c.l[k]=m; st[top++]=c; } } busy--; pthread_cond_broadcast(&cv);} pthread_mutex_unlock(&mx); return 0; }
int main(int ac,char**av){ FILE*f=fopen(av[1],"r"); int T=atoi(av[2]); t=atof(av[3]); cmax=atol(av[4]); if(fscanf(f,"%d",&need)!=1)return 1; for(int j=0;j<K;j++)if(fscanf(f,"%lf",q+j)!=1)return 1; for(int s=0;s<S;s++)for(int j=0;j<K;j++)for(int k=0;k<W;k++)for(int i=0;i<A;i++)if(fscanf(f,"%lf",&a[s][j][k][i])!=1)return 1; for(int j=0;j<K;j++)if(q[j]<=t)return 2;
  if(ac>5){ double w[A]; for(int i=0;i<A;i++)w[i]=atof(av[5+i]); int n1=0,n2=0; for(int s=0;s<S;s++){double F,g[A],L,h[A]; ev(s,w,&F,g,&L,h); n1+=F<=100+1e-9; n2+=L>=-1e-12; } printf("%d %d\n",n1,n2); return 0; }
  cap=1<<16; st=malloc(cap*sizeof(box)); box b; for(int i=0;i<A;i++){b.l[i]=0;b.u[i]=1;} b.dep=0; st[top++]=b; pthread_t th[64]; for(int i=0;i<T;i++)pthread_create(th+i,0,work,0); for(int i=0;i<T;i++)pthread_join(th[i],0); printf("%s t %.12f boxes %ld smallest width %.2e\n",fail?"FAILED":"PROVED",t,cnt,wm); return 0; }
EOF
cat > saa2.py <<'EOF'
import sys,subprocess; from nl import *; from ledger import rec; import numpy as np
P=read('saa_2'); nz=lambda k:{j:c for j,c in P.J[k].items() if c}; W=list(range(3600,3605)); t_=3605; X=np.array(min([solx(P,z) for z in readsol('saa_2').values()],key=lambda x:objective(P,x)))
def factors(e):
    out=[]
    def w(u):
        if u[0]=='*': [w(b) for b in u[1:]]
        elif u[0]=='+':
            c=np.zeros(5); one=0.
            for b in u[1:]:
                if b[0]=='n': one+=float(b[1])
                elif b[0]=='*': assert b[1][0]=='n' and b[2][0]=='v'; c[b[2][1]-3600]+=float(b[1][1])
                elif b[0]=='v': c[b[1]-3600]+=1
                elif b[0]=='neg' and b[1][0]=='v': c[b[1][1]-3600]-=1
                elif b[0]=='neg' and b[1][0]=='*': c[b[1][2][1]-3600]-=float(b[1][1][1])
                else: raise ValueError(b)
            assert one==1; out.append(c)
        else: raise ValueError(u[0])
    w(e); return np.array(out)
G={}
for k in range(2000):
    e=P.con[k]; assert e[0]=='neg' and P.cl[k]==P.cu[k]==0; (v,c),=nz(k).items(); assert c==1; f=factors(e[1]); assert f.shape==(13,5),f.shape; G[v]=f
A=np.zeros((200,10,13,5)); q=np.zeros(10); prev=None
def bil(e):                                  # -((c + x_u + t)*x_g)
    assert e[0]=='neg' and e[1][0]=='*'; s,g=e[1][1],e[1][2]; c=[float(b[1]) for b in s[1:] if b[0]=='n']; v=sorted(b[1] for b in s[1:] if b[0]=='v'); assert len(c)==1 and len(v)==2 and t_ in v; v.remove(t_); return c[0],v[0],g[1]
nxt={}
for k in range(2000,3800): (y,c),=nz(k).items(); assert c==1; c0,u,g=bil(P.con[k]); nxt[u]=(y,-c0,g)
z2=[k for k in range(P.m) if P.cl[k]==0 and P.cu[k]==np.inf and len(nz(k))==3 and nz(k).get(t_)==1]; Z={}
for k in z2: r=nz(k); z=[j for j in r if j in P.int]; o=[j for j in r if j not in (t_,z[0])]; assert len(z)==1 and r[o[0]]==1; Z[o[0]]=(-r[z[0]],z[0])
for s in range(200):
    r=nz(3800+s); assert r=={1800+s:1.,3606+s:-100.} and P.cl[3800+s]==P.cu[3800+s]==0; A[s,0]=G[3606+s]; u=1800+s; zs=None
    for j in range(10):
        qq,z=Z[u]; assert zs in (None,z); zs=z; assert s==0 or q[j]==qq; q[j]=qq
        if j<9: y,c0,g=nxt[u]; assert c0==qq; A[s,j+1]=G[g]; u=y
    assert z==4207+s and nz(4003+s)=={3606+s:1.,4007+s:-1.}
assert P.cl[4203]==P.cl[6204]==180 and set(nz(4203))==set(range(4007,4207)) and set(nz(6204))==set(range(4207,4407)) and nz(4002)=={j:-1. for j in W} and P.cl[4002]==P.cu[4002]==-1 and all(P.lb[j]==0 for j in W)
ub=objective(P,X); print('q',q,'listed',ub,'viol',violation(P,X),'w',X[W]); open('runs/saa2.txt','w').write('180\n'+' '.join('%.17g'%v for v in q)+'\n'+'\n'.join(' '.join('%.17g'%v for v in r) for r in A.reshape(-1,5)))
run=lambda *a:subprocess.run(['./saa2','runs/saa2.txt',*map(str,a)],capture_output=True,text=True)
for t in (ub+1e-6,ub*(1-1e-4),ub-.1): print('scenarios ok at listed w, t=%.6f:'%t,run(1,'%.17g'%t,0,*['%.17g'%v for v in X[W]]).stdout.strip())
if __name__=='__main__' and len(sys.argv)>2:
    for rel in map(float,sys.argv[3].split(',')):
        o=run(sys.argv[1],'%.17g'%(ub*(1-rel)),sys.argv[2]); print('rel',rel,o.stdout.strip(),o.stderr.strip()[-60:],flush=True)
        if 'PROVED' in o.stdout: r=rec('saa_2',ub*(1-rel),'numeric-cert','each scenario condition is convex in the portfolio after discounting; branch and bound over the 4-dim simplex with tangent bounds (%s boxes): fewer than 180 scenarios can hold for t below the bound'%o.stdout.split()[4],x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')},flush=True)
        else: break
EOF
clang -O3 -mcpu=native -ffast-math -fno-finite-math-only -o saa2 saa2.c && perl -e 'alarm 110; exec @ARGV' .venv/bin/python saa2.py 6 3000000 0.05,0.01,0.001,0.00009 2>&1 | cut -c1-300
