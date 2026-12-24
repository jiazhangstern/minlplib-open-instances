import sys,subprocess,re; from show import *; from ledger import rec; import numpy as np
P=read('ex8_4_6'); X=np.array(min([solx(P,z) for z in readsol('ex8_4_6').values()],key=lambda x:objective(P,x))); inc=objective(P,X)
ts=[]; ds=[]
for k in range(8):
    e=s(P.con[k]); m=re.findall(r'exp\(\(-([\d.e+-]+)\*x(\d+)\)\)\*x(\d+)',e); assert len(m)==3 and len({a for a,_,_ in m})==1 and sorted((int(b),int(c)) for _,b,c in m)==[(3,0),(4,1),(5,2)],e; ts.append(float(m[0][0])); assert {j:c for j,c in P.J[k].items() if c}=={6+k:-1.} and P.cl[k]==P.cu[k]==0
o=s(P.obj); 
for k in range(8): m=re.search(r'\(\(-([\d.e+-]+) \+ x%d\)/x%d\)\^2'%(6+k,6+k),o); ds.append(float(m.group(1)))
rng=np.random.default_rng(0)
for _ in range(20): x=rng.uniform(.1,1,P.n); assert abs(objective(P,x)-sum((1-d/x[6+k])**2 for k,d in enumerate(ds)))<1e-12*(1+objective(P,x))
print('t',ts,'d',ds,'inc',inc,'viol',violation(P,X),'x',X[:6]); open('runs/fit3.txt','w').write('\n'.join('%.17g %.17g'%a for a in zip(ts,ds)))
print(subprocess.run(['./fit3','runs/fit3.txt','1','%.17g'%(inc*1.5),'1',*['%.17g'%v for v in X[:6]]],capture_output=True,text=True).stdout.strip(),flush=True)
for rel in map(float,sys.argv[3].split(',')):
    r=subprocess.run(['./fit3','runs/fit3.txt',sys.argv[1],'%.17g'%(inc*(1-rel)),sys.argv[2]],capture_output=True,text=True); print('rel',rel,r.stdout.strip(),r.stderr.strip()[-160:],flush=True)
    if 'PROVED' not in r.stdout: break
    q=rec('ex8_4_6',float(inc*(1-rel)),'numeric-cert','branch and bound on the three decay rates; multiplier bound for the convex coefficient fit with second-order enclosures (%s boxes)'%r.stdout.split()[4],x=list(X)); print({k:q[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')},flush=True)
