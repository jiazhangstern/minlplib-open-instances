"""re-verify and record.  python record.py NAME...   (table R below). every point is re-evaluated on the original model; improvements measured against the best live bound."""
import sys,json,os; sys.path[:0]=['work','.']
from show import *; from fractions import Fraction
D='HOME/Library/CloudStorage/Dropbox/minlplib-open-B/'; LB=json.load(open(D+'live_bounds.json'))
def live(n,s):
    f=[(float(d['bound']),d['solver']) for d in LB[n]['duals'] if abs(float(d['bound']))<1e19]; p=[float(v) for v in LB[n]['primals']]
    b=(max if s=='min' else min)(f) if f else (None,None); return b,(min(p) if s=='min' else max(p)) if p else None
def pt(n):
    fn='work/sol/%s.sol'%n
    if not os.path.exists(fn): return None
    P=read(n); return P,solx(P,{l.split()[0]:float(l.split()[1]) for l in open(fn) if len(l.split())>=2})
def rec(n,dual,cls,how,checks,closed_how=None,notes=None,infeasible=False):
    q=pt(n); P=q[0] if q else read(n); s=P.sense; (lb,lw),lp=live(n,s); sg=1 if s=='min' else -1; r=dict(name=n,sense=s,live_bound=lb,live_solver=lw,live_primal=lp)
    if q:
        o,v=objective(P,q[1]),violation(P,q[1]); assert v<=1e-9,(n,v); r.update(my_primal=float(o),my_primal_violation=float(v),primal_improved=bool(lp is None or sg*(lp-o)>1e-9*max(1,abs(o))))
    c=[x for x in (lp,r.get('my_primal')) if x is not None]; best=(min(c) if s=='min' else max(c)) if c else None; r['best_primal']=best
    r.update(new_dual=None if dual is None else float(dual),cls=cls,how=how,checks=checks,infeasible=infeasible)
    if dual is not None:
        assert best is None or infeasible or sg*(best-dual)>=-1e-6*max(1,abs(best)),(n,best,dual)
        r['bound_improved']=bool(lb is None or sg*(dual-lb)>1e-9*max(1,abs(lb))); r['relgap']=None if best is None else abs(best-dual)/max(1e-9,min(abs(best),abs(dual)))
    r['closed']=bool(infeasible or (r.get('relgap') is not None and r['relgap']<=1e-4))
    if notes: r['notes']=notes
    json.dump(r,open('results/%s.json'%n,'w'),indent=1)
    if q and r.get('primal_improved'):
        os.makedirs('results/sol',exist_ok=True); open('results/sol/%s.sol'%n,'w').write(open('work/sol/%s.sol'%n).read())
    print(n,'primal',r.get('my_primal'),'(live %s)'%lp,'bound',dual,'(live %s)'%lb,'gap',r.get('relgap'),'CLOSED' if r['closed'] else ''); return r
