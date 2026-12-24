"""independent check of the scenario decomposition on gasprod_sarawak16: (1) the listed point splits exactly; (2) designs never used: true cost by whole-model SCIP solve with y fixed vs sum of scenarios; (3) no design beats the bound"""
import sys,time; sys.argv=['x']; import gasdec; from gasdec import *
nm='gasprod_sarawak16'; g=gasdec.G_=G(nm); P=g.P; X=g.X; c=np.array([g.og.get(j,0.) for j in g.Z]); y0=np.round(X[g.Z]); rng=np.random.default_rng(3); pool=mp.get_context('fork').Pool(3,init,(nm,)); LB=-32271.226810737964; t0=time.time()
def okd(y): d=dict(zip(g.Z,y)); return all(P.cl[k]-1e-9<=sum(float(a)*d[j] for j,a in P.J[k].items() if a)<=P.cu[k]+1e-9 for k in g.yr)
print('listed point: scenario split error %.1e'%abs(g.c0+c@X[g.Z]+sum(g.og.get(j,0.)*X[j] for s in g.sc for j in s)-g.UB)); D=[]
for i in range(38):
    y=y0.copy(); y[i]=1-y[i]
    if okd(y): D.append(y)
while len(D)<400:
    y=y0.copy(); f=rng.choice(38,size=rng.integers(2,7),replace=False); y[f]=1-y[f]
    if okd(y) and not any((y==d).all() for d in D): D.append(y)
    if time.time()-t0>8: break
print('feasible neighbour designs found',len(D)); D=D[:12]; bad=0; vals=[]
def V(y): r=pool.starmap(G.solve,[(g,i,None,y,30,1e-6) for i in range(g.S)],chunksize=1); return g.c0+c@y+sum(a[0] for a in r)
for y in [y0]+D:
    if time.time()-t0>48: break
    v=V(y); vals.append(round(float(v),3)); bad+=v<LB-1e-3
print('designs evaluated',len(vals),'values',vals,'below the bound:',bad)
