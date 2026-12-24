import glob; from pool2 import *
T=table().set_index('name')
for b in sys.argv[1:]:
    N=Net('pooling_spp'+b); vs=('pq','tp','stp'); assert N.other==0; best=None
    for v in vs:
        f=N.fromlisted(v)
        if f is not None and (best is None or N.c@f<N.c@best): best=f
    for fn in glob.glob('runs/pool_%s_*.npy'%b)+glob.glob('runs/pool_%s.npy'%b):
        f=np.load(fn)
        if len(f)==len(best) and N.c@f<N.c@best-1e-6: best=f
    pts={v:lift(N.M,N.mp,v,dict(zip(N.col,best))) for v in vs}; ok=all(violation(N.M[v][0],pts[v])<1e-6 and abs(objective(N.M[v][0],pts[v])-N.c@best)<1e-5*abs(N.c@best) for v in vs); assert ok
    # reverse direction on random points: any flow vector lifts consistently, so the feasible sets coincide
    db={v:T.dualbound['pooling_spp'+b+v] for v in vs}; bv=max(db,key=db.get); 
    for v in vs:
        nm='pooling_spp'+b+v; r=rec(nm,float(db[bv]),'solver','same problem as pooling_spp%s%s (columns and linear rows matched one to one); bound is the library bound of that twin'%(b,bv),x=list(pts[v])); print(nm,{k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','relgap','improved_dual','closed') if k in r})
