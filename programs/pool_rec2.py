"""verified points (all three versions) + best LIVE bound of the three equivalent versions"""
import glob,json; from pool2 import *
L=json.load(open('live_bounds.json'))
for b in sys.argv[1:]:
    N=Net('pooling_spp'+b); vs=('pq','tp','stp'); assert N.other==0; c=[]
    for v in vs:
        f=N.fromlisted(v)
        if f is not None: c.append((float(N.c@f),'listed '+v,f))
    for fn in glob.glob('runs/pb_%s.npy'%b)+glob.glob('runs/pbs_%s_*.npy'%b)+glob.glob('runs/pool_%s*.npy'%b):
        f=np.load(fn)
        if len(f)==len(N.c): c.append((float(N.c@f),fn,f))
    c.sort(key=lambda t:t[0]); done=False
    for val,src,f in c:                      # best candidate that every version's own evaluator accepts
        pts={v:lift(N.M,N.mp,v,dict(zip(N.col,f))) for v in vs}; vi={v:violation(N.M[v][0],pts[v]) for v in vs}; ob={v:objective(N.M[v][0],pts[v]) for v in vs}
        if all(vi[v]<1e-6 and abs(ob[v]-val)<1e-7*abs(val) for v in vs): done=True; break
        print('  rejected',src,val,vi)
    assert done
    D=[(float(d['bound']),d['solver'],v) for v in vs for d in L['pooling_spp'+b+v]['duals'] if d['bound'] not in (None,'')]; D=[t for t in D if np.isfinite(t[0]) and abs(t[0])<1e9]; bb,sv,bv=max(D,key=lambda t:t[0])
    assert bb<=val+1e-6*abs(val), ('bound above point',bb,sv,bv,val)
    print(b,'point %.4f (%s) max viol %.1e | best live bound %.4f %s on %s | gap %.2e'%(val,src,max(vi.values()),bb,sv,bv,(val-bb)/abs(val)))
    for v in vs:
        nm='pooling_spp'+b+v; r=rec(nm,bb,'solver','same problem as pooling_spp%s%s (columns and linear rows matched one to one); bound is the live library bound of %s on that version'%(b,bv,sv),x=list(pts[v])); print('   ',nm,{k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','relgap','closed') if k in r})
