from ipo import *; from pf2 import *
nm=sys.argv[1]; P=read(nm); K=canon2(P); soc(K); lo,hi=tighten(K); st,val,y,lam,Zs,xs=relax2(K,lo,hi); Z=sorted(K.z)
print(nm,st,val,'z<0.99:',[(P.vn[z],round(xs[z],3)) for z in Z if xs[z]<.99][:12],flush=True); L=Loc(P,cpu=25)
rng=np.random.default_rng(0); best=None
polar=nm.endswith('p')
x0=np.zeros(P.n)
for j in range(P.n):
    if j not in K.volt: x0[j]=xs[j]
for b,w in K.bus.items():
    if polar: x0[b]=math.sqrt(max(xs[w],0))
if not polar:
    K0=canon(P)
    for k,s in enumerate(sorted(K0.bus)): x0[s[0]]=math.sqrt(max(xs[K.bus[k]],0))
for th in (.5,.9,.2,.97):
    fix={z:float(xs[z]>th) for z in Z}; x,o,v,s=L(x0,fix); print('  thr',th,'off',sum(1-a for a in fix.values()),o,'viol %.1e'%v,s,flush=True)
    if v<1e-7 and (best is None or o<best[0]): best=(o,x)
if best: np.save(f'runs/prim_{nm}.npy',best[1])
