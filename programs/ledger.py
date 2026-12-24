"""ledger: one JSON per instance. cls: 'exact' (integer/exhaustive), 'theorem' (published theorem + checked model), 'rigorous' (interval/rational certificate),
'numeric' (bound from a floating-point solver, corrected for solver residuals), 'solver' (B&B solver claim at its tolerances)"""
from nl import *
import json
RES=ROOT+'/results/'
T=None
def rec(name,dual,cls,how,primal=None,x=None,optimal=False):
    global T
    if T is None: T=table().set_index('name')
    P=read(name) if x is not None else None; sense=T.objsense[name].strip(); assert sense in('min','max') and (P is None or P.sense==sense); s=1 if sense=='min' else -1; old=T.dualbound[name]; pb=T.primalbound[name]
    r=dict(name=name,sense=sense,listed_dual=None if not np.isfinite(old) else float(old),listed_primal=None if not np.isfinite(pb) else float(pb),new_dual=float(dual),cls=cls,how=how,optimal=bool(optimal))
    if x is not None:
        o=objective(P,x); v=violation(P,x); r.update(new_primal=float(o),viol=float(v))
        with open(RES+'sol/'+name+'.sol','w') as f: f.write('objvar %.15g\n'%o+''.join('%s %.17g\n'%(P.vn[j],x[j]) for j in range(P.n) if x[j]))
    best=pb
    if x is not None and v<=1e-6 and (not np.isfinite(pb) or s*(pb-o)>0): best=o
    r['best_primal']=None if not np.isfinite(best) else float(best)
    r['relgap']=None if not np.isfinite(best) else abs(best-dual)/max(1e-12,min(abs(best),abs(dual))) if min(abs(best),abs(dual))>0 else abs(best-dual)
    r['closed']=bool(optimal or (r['relgap'] is not None and r['relgap']<=1e-4)); r['relgap']=None if r['relgap'] is None else float(r['relgap'])
    r['improved_dual']=bool(not np.isfinite(old) or s*(dual-old)>1e-9*max(1,abs(old))); f=RES+name+'.json'
    if os.path.exists(f):
        q=json.load(open(f))
        if x is None and 'new_primal' in q and q.get('viol',1)<=1e-6 and (r['best_primal'] is None or s*(r['best_primal']-q['new_primal'])>0):   # keep an earlier verified better point
            r.update(new_primal=q['new_primal'],viol=q['viol'],best_primal=q['new_primal']); best=q['new_primal']; r['relgap']=float(abs(best-dual)/max(1e-12,min(abs(best),abs(dual)))) if min(abs(best),abs(dual))>0 else float(abs(best-dual)); r['closed']=bool(optimal or r['relgap']<=1e-4)
        if s*(q['new_dual']-dual)>0 and x is None: return q
    json.dump(r,open(f,'w'),indent=1); return r
