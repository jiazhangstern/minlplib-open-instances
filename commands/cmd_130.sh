# recorded: ex8_4_2, ex8_4_7
cd . && cat > eiv.py <<'EOF'
import sys,subprocess,itertools,math; from nl import *; from show import *; from ledger import rec; import numpy as np
from mpmath import iv, mpf
def ex842():
    P=read('ex8_4_2'); X=min([solx(P,q) for q in readsol('ex8_4_2').values()],key=lambda x:objective(P,x)); rng=np.random.default_rng(0)
    xi=[]; yi=[]                                 # data from the objective, by evaluation
    f=lambda x:objective(P,x); z=np.zeros(P.n); f0=f(z)
    for j in range(24):
        e=z.copy(); e[j]=1; a=f(e)-f0; e[j]=2; b=f(e)-f0
        if j<10: assert abs((b-2*a)/2-1)<1e-9; xi.append(round((1-a)/2,6))
        elif 13<=j<23: assert abs((b-2*a)/2-1)<1e-9; yi.append(round((1-a)/2,6))
        else: assert a==b==0
    assert abs(f0-sum(v*v for v in xi+yi))<1e-9
    for _ in range(200):                         # rows: y = x23 + x10 x + x11 x^2 + x12 x^3
        x=rng.normal(size=P.n); 
        for k in range(10): assert abs(activity(P,x,k)-(x[23]+x[10]*x[k]+x[11]*x[k]**2+x[12]*x[k]**3-x[13+k]))<1e-9 and P.cl[k]==P.cu[k]==0
    nod=[-.5,2.3,5.1,7.9]; F=lambda t:X[23]+X[10]*t+X[11]*t*t+X[12]*t**3
    ks=[0,3,6,9]; T=[iv.mpf([P.lb[k],P.ub[k]]) for k in ks]; Y=[iv.mpf([P.lb[13+k],P.ub[13+k]]) for k in ks]; rng_=[]
    for s in nod:                                # cubic is within Y_k at some t in T_k -> interval Lagrange interpolation bounds its node values
        v=iv.mpf(0)
        for a in range(4):
            u=Y[a]
            for b in range(4):
                if b!=a: u=u*((iv.mpf(s)-T[b])/(T[a]-T[b]))
            v+=u
        rng_.append((float(v.a)-1e-6,float(v.b)+1e-6))
    print('node ranges',[(round(a,2),round(b,2)) for a,b in rng_]); ub=objective(P,X); assert violation(P,X)<1e-7
    L=['2 4 10 %.17g'%ub]+['%.17g %.17g %.17g'%(s,a,b) for s,(a,b) in zip(nod,rng_)]+['%.17g %.17g %.17g %.17g'%(P.lb[k],P.ub[k],xi[k],yi[k]) for k in range(10)]; return P,X,ub,L,[F(s) for s in nod]
def ex847():
    P=read('ex8_4_7'); X=min([solx(P,q) for q in readsol('ex8_4_7').values()],key=lambda x:objective(P,x)); f=lambda x:objective(P,x); z=np.zeros(P.n); f0=f(z); w=np.ones(P.n); c=np.zeros(P.n)
    A=[2*i for i in range(10)]; T=[2*i+1 for i in range(10)]; A0=[32+3*i for i in range(10)]; B=[33+3*i for i in range(10)]; T0=[34+3*i for i in range(10)]
    for j in range(P.n):
        e=z.copy(); s=100. if j in A+A0+B else 1.; e[j]=1/s; a=f(e)-f0; e[j]=2/s; b=f(e)-f0
        if j in A+T+A0+B+T0: assert abs((b-2*a)/2-1)<1e-6,(j,a,b); c[j]=round((1-a)/2,5)
        else: assert a==b==0
    assert abs(f0-sum(c*c))<1e-6*f0; rng=np.random.default_rng(1)
    for _ in range(200):                         # sampled points built from (k0,E,T,a) satisfy every row, and the objective equals the five squares
        k0=rng.uniform(1e-4,.1);E=rng.uniform(5,15); x=np.zeros(P.n); x[20]=k0;x[21]=E; tot=0
        for i in range(10):
            t=rng.uniform(P.lb[T[i]],P.ub[T[i]]); a=rng.uniform(50,95); u=100*k0*math.exp(-(800/t-1)*E); x[T[i]]=t;x[A[i]]=a/100;x[22+i]=u/100;x[A0[i]]=a*(1+u)/100;x[B[i]]=u*a/100;x[T0[i]]=t-10*u*a
            tot+=(a*(1+u)-c[A0[i]])**2+(a-c[A[i]])**2+(u*a-c[B[i]])**2+(t-10*u*a-c[T0[i]])**2+(t-c[T[i]])**2
        v=max(abs(activity(P,x,k)-P.cl[k]) for k in range(P.m)); assert v<1e-9 and abs(tot-f(x))<1e-7*tot,(v,tot,f(x))
    assert all(P.cl[k]==P.cu[k]==0 for k in range(P.m)); ub=objective(P,X); assert violation(P,X)<1e-7
    nod=[.2,.06]; ln=(math.log(100*P.lb[20]),math.log(100*P.ub[20])); L=['7 2 10 %.17g'%ub]
    for s in nod: L.append('%.17g %.17g %.17g'%(s,ln[0]-P.ub[21]*s-1e-9,ln[1]-P.lb[21]*s+1e-9))
    L+=[' '.join('%.17g'%v for v in (P.lb[T[i]],P.ub[T[i]],c[A0[i]],c[A[i]],c[B[i]],c[T0[i]],c[T[i]])) for i in range(10)]
    return P,X,ub,L,[math.log(100*X[20])-X[21]*s for s in nod]
if __name__=='__main__':
    nm,T,mx,rel,M=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5]; P,X,ub,L,c=ex842() if nm=='ex8_4_2' else ex847(); fn='runs/%s.eiv'%nm; open(fn,'w').write('\n'.join(L)+'\n'); print(nm,'listed point value',ub,'centre',c,flush=True)
    o=subprocess.run(['./eiv',fn,'1','0',rel,M]+['%.17g'%v for v in c],capture_output=True,text=True); print(o.stdout.strip(),flush=True); assert o.returncode==0
    if int(mx)>0:
        o=subprocess.run(['./eiv',fn,T,mx,rel],capture_output=True,text=True); print(o.stderr[-600:],o.stdout.strip(),flush=True)
        if o.returncode==0:
            b=float(o.stdout.split()[-1]); r=rec(nm,b,'numeric-cert','fit parameters branched in R^%s, one-dimensional inner minimisation per data point, second-order interval bound, complete tree (%s boxes)'%(L[0].split()[1],o.stdout.split()[2]),x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
EOF
perl -e 'alarm 55; exec @ARGV' .venv/bin/python eiv.py ex8_4_7 4 200000 5e-5 0.05 2>&1 | tail -12 | cut -c1-300; perl -e 'alarm 55; exec @ARGV' .venv/bin/python eiv.py ex8_4_2 4 0 5e-5 1 2>&1 | tail -6 | cut -c1-300
