"""counts for both sessions on the 522, against the live MINLPLib pages and the literature labels"""
from merge_b import *; from collections import Counter
LV=json.load(open('live_bounds.json'))
for n_,pt_ in REFUTED.items():
    if pt_ is not None: LV[n_]['duals']=[d for d in LV[n_]['duals'] if not float(d['bound'])>pt_+1e-6]; LV[n_]['primals'].append(pt_)
T_=table().set_index('name'); num=lambda v:None if v in (None,'None','') or float(v)!=float(v) or math.isinf(float(v)) else float(v)
def info(n):
    s='max' if str(T_.objsense.get(n,'min')).startswith('max') else 'min'; sg=1 if s=='min' else -1; lp=[num(v) for v in LV[n]['primals']]; lp=[v for v in lp if v is not None]; lb=[num(d['bound']) for d in LV[n]['duals']]; lb=[v for v in lb if v is not None]
    recs=[r for r in (A.get(n),R.get(n)) if r]; bp=[num(r.get('best_primal')) for r in recs]; bp=[v for v in bp if v is not None]; bd=[num(r.get('new_dual')) for r in recs]; bd=[v for v in bd if v is not None]
    f=min if s=='min' else max; g=max if s=='min' else min; return s,sg,(f(lp) if lp else None),(g(lb) if lb else None),(f(bp) if bp else None),(g(bd) if bd else None)
tol=lambda a,b:abs(a-b)<=1e-4*max(min(abs(a),abs(b)),1e-9)+1e-9
REF=set(REFUTED); one-=REF; rest=[n for n in O if n not in al and n not in one]  # listed single-solver bounds refuted by a verified point
touched=set(A)|set(R); C1=Counter(); lists={}
def put(k,n): C1[k]+=1; lists.setdefault(k,[]).append(n)
for n in O:
    s,sg,lp,lb,bp,bd=info(n); inf=any(r.get('infeasible') for r in (A.get(n,{}),R.get(n,{})))
    st='closed' if n in al else 'one-solver, not ours' if n in one else 'open'
    if n in touched or n in H['handed_over']: put('tried',n)
    put('status '+st+(' tried' if n in touched else ' no record'),n)
    if n in al:
        w='known' if n in one else 'beyond'
        if inf: put(w+' infeasible',n)
        elif any(r.get('unbounded') for r in (A.get(n,{}),R.get(n,{}))): put(w+' unbounded',n)
        elif lp is None: put(w+' no live point',n)
        elif bp is not None and sg*(lp-bp)>1e-6*max(1,abs(lp)): put(w+' better value than live',n)
        elif bp is not None and tol(lp,bp): put(w+' value matches live',n)
        else: put(w+' OTHER',n)
    elif n in rest:
        b=bd is not None and (lb is None or sg*(bd-lb)>1e-6*max(1,abs(lb))); p=bp is not None and (lp is None or sg*(lp-bp)>1e-6*max(1,abs(lp))); put('open: '+('better bound and point' if b and p else 'better bound' if b else 'better point' if p else 'no gain'),n)
    else:
        b=bd is not None and lb is not None and sg*(bd-lb)>1e-6*max(1,abs(lb)); put('one-solver not ours: '+('tried' if n in touched else 'no record')+(' BETTER' if b else ''),n)
if __name__=='__main__':
    for k in sorted(C1): print(k,C1[k])
    for k in lists:
        if 'OTHER' in k or 'BETTER' in k or 'better value' in k or 'no live point' in k or 'infeasible' in k or 'unbounded' in k or k in('open: better point','open: better bound and point'): print(k,lists[k][:40])
    by=[n for n in al if n not in one]; print('literature of',len(by),Counter(L[n]['literature']['status'] for n in by)); print('second session',{n:(L[n]['literature']['status'],L[n]['literature']['source']) for n in cb})
    print('evidence beyond',Counter((R[n] if n in cb else A[n]).get('cls') for n in by)); print('not searched',[n for n in by if L[n]['literature']['status']=='not searched']); print('live fetched',set(str(L[n]['literature']['checked']) for n in by))
