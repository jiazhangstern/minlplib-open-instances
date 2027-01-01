"""in which part of each state file does one true plan lie, and at which bound was that part closed?
python work/own_where.py POINT.sol STATES..."""
import sys; F_=sys.argv[1]; S_=sys.argv[2:]; sys.argv=['x','1','1']+S_
src=open('work/own_plans.py').read().split("if __name__=='__main__':")[0]; exec(src)
from check_case import loadsol
f,z=loadsol(cm,F_); f=np.array(f,float); z=[int(round(v)) for v in z]; f,z,lt=canon(f,z); x,H_=point(f,z); T=sum(z); print('plan',obj(x),'violation %.1e'%viol(x),'transfers',T,'late',lt)
for s in S_:
    tr={}
    for l in open(s).read().split('\n')[1:]:
        if l.strip().endswith('}'): r=json.loads(l); tr.setdefault(r['p'],[]).append(r)
    todo=['']; out=[]
    while todo:
        p=todo.pop(); L=tr.get(p,[]); c=[r for r in L if r['st'] in ('Cutoff','Infeasible')]
        if c: out.append(('CLOSED at %.4f target %s seed %s'%(c[-1]['ub'],c[-1].get('obj'),c[-1].get('seed')),p)); continue
        a=[r['ask'] for r in L if r.get('ask')] or [w[len(p):].split()[0].split('=')[0] for w in tr if w.startswith(p+(' ' if p else '')) and w!=p][:1]
        if not a: out.append(('OPEN, last bound %s'%(L[-1]['ub'] if L else None),p)); continue
        k=X.parse(a[-1]+'=0')[0][0]; todo.append((p+' %s=%d'%(a[-1],answer(k,f,z,H_))).strip())
    import os
    if os.environ.get('TOPOUT'):
        p=out[0][1]; c=[r for r in tr[p] if r['st']=='Cutoff'][-1]; json.dump([[float(obj(x)),p,c.get('vv',''),None,c['ub'],c['obj']]],open(os.environ['TOPOUT'],'w'))
    for o,p in out: print(s,'|',o,'| depth',p.count('='),'|',p[:200])
