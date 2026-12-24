import sys,subprocess; from nl import *; from show import *; from ledger import rec; import numpy as np
nm=sys.argv[1]; P=read(nm); nz=lambda k:{j:c for j,c in P.J[k].items() if c}; X=np.array(min([solx(P,q) for q in readsol(nm).values()],key=lambda x:objective(P,x))); N=37; rng=np.random.default_rng(0)
D=[]
for i in range(N):
    q=full_poly(P,1+i); T={tuple(sorted(k)):v for k,v in q.items() if v}; a=-T[tuple(sorted((114+i,i,111)))]; exp={tuple(sorted((114+37*k+i,37*k+i,111+k))):-a for k in range(3)}; exp[(227+i,)]=1.; assert set(T)==set(exp) and all(abs(T[t]-exp[t])<1e-15 for t in exp) and P.cl[1+i]==P.cu[1+i]==-1 and (P.lb[227+i],P.ub[227+i])==(0,1); D.append(1/a)
assert all((P.lb[j],P.ub[j])==(.4,1) for j in range(111)); L0=[];H0=[]
for k in range(3): r=nz(39+k); assert r=={**{114+37*k+i:6. for i in range(N)},264+k:-168.} and P.cu[39+k]==0; a=nz(42+k); b=nz(45+k); assert a[111+k]==b[111+k]==1 and P.cl[42+k]==0 and P.cu[45+k]==0; L0.append(-a[264+k]); H0.append(-b[264+k])
for _ in range(50): v=rng.uniform(1,300,3); x=np.zeros(P.n); x[111:114]=v; assert abs(activity(P,0,x)+.98488578017961*np.sqrt(v).sum())<1e-9
f=2.45; assert nz(38)=={226:1.,264:-f,265:-f,266:-f} and nz(0)=={225:1.}; ub=objective(P,X); fn='runs/%s.kp'%nm
print(nm,'listed',ub,'viol',violation(P,X),'size ranges',list(zip(L0,H0)))
print('note: x_k<=ub requires V_k>=%s when used although variable bound says V_k>=lb always'%L0, [P.lb[111+k] for k in range(3)])
open(fn,'w').write('%d %.17g %.17g %.17g\n'%(N,.98488578017961,f,ub)+'\n'.join('%.17g %.17g'%t for t in zip(L0,H0))+'\n'+'\n'.join('%.17g %.17g %d %d %d'%(D[i],2*D[i],*[int(P.ub[114+37*k+i]) for k in range(3)]) for i in range(N)))
print(subprocess.run(['./kport',fn,'1','0','0']+['%.12g'%v for v in X[111:114]],capture_output=True,text=True).stdout.split('\n')[0])
o=subprocess.run(['./kport',fn,sys.argv[2],sys.argv[3],sys.argv[4]],capture_output=True,text=True); print(o.stdout.strip(),o.stderr.strip())
if 'PROVED' in o.stdout: b=float(o.stdout.split()[-1]); r=rec(nm,b,'numeric-cert','three reactor sizes branched, exact DP over products for batch counts in every size box (%s boxes)'%o.stdout.split()[2],x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
