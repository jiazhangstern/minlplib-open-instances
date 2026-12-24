"""checks of the generated interval evaluator: random boxes, random points inside, every variable value / gradient-based range / Lagrangian must contain the independently computed value (python evaluator ev, separate code path)"""
src=open('anncum.py').read().split("\nC='''")[0]; exec(src)
import subprocess,time
open('anncum_c.c','w').write('''#include "anncum_gen.h"
int main(){ I*v=malloc((NV+1)*sizeof(I)); double a[5],b[5]; while(scanf("%lf %lf %lf %lf %lf %lf %lf %lf %lf %lf",a,a+1,a+2,a+3,a+4,b,b+1,b+2,b+3,b+4)==10){ for(int i=0;i<=NV;i++) v[i].l=-1e300,v[i].h=1e300; int s=eval(a,b,v); printf("%d",s); if(s==1) for(int i=0;i<=NV;i++) printf(" %.17g %.17g",v[i].l,v[i].h); printf("\\n"); } return 0; }''')
subprocess.run('clang -O2 -march=native -DNOVIOL -o anncum_c anncum_c.c -lm',shell=True,check=True) if 'static __thread' not in open('anncum_gen.h').read() else None
rng=np.random.default_rng(5); lo=np.array([lb[j] for j in IN]); hi=np.array([ub[j] for j in IN]); B=[]
for t in range(400):
    w=10**rng.uniform(-4,-0.6); c=lo+(hi-lo)*rng.random(5) if t%2 else np.clip(x0+(hi-lo)*rng.normal(size=5)*.05,lo,hi); B.append((np.maximum(lo,c-w*(hi-lo)/2),np.minimum(hi,c+w*(hi-lo)/2)))
out=subprocess.run('./anncum_c',shell=True,input='\n'.join(' '.join(repr(float(z)) for z in np.r_[a,b]) for a,b in B),capture_output=True,text=True).stdout.splitlines(); st={0:0,1:0,2:0}; bad=badinf=pts=0; slack=1e9
LBv=np.array(lb);UBv=np.array(ub); t0=time.time()
for (a,b),l in zip(B,out):
    q=l.split(); s=int(q[0]); st[s]+=1
    if s==1: r=np.array(list(map(float,q[1:]))).reshape(-1,2)
    for k in range(3 if s!=2 else 0):
        x=a+(b-a)*(rng.random(5) if k else rng.integers(0,2,5)); v=ev(x); pts+=1
        if s==1:
            v=np.r_[v,v[ob]-sum(m*(v[j]-bb) for j,m,bb in MU)]; tol=1e-9*(1+abs(v)); bad+=int(((v<r[:,0]-tol)|(v>r[:,1]+tol)).any())
        else: badinf+=int(((v>=LBv-1e-9*(1+abs(LBv)))&(v<=UBv+1e-9*(1+abs(UBv)))).all())      # box called infeasible but the point satisfies all bounds
    if time.time()-t0>50: break
print('boxes by status (0 infeasible, 1 bounded, 2 division)',st,'points',pts,'range violations',bad,'feasible points in boxes called infeasible',badinf)
