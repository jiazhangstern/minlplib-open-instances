from show import *; from common import table; from nl import activity; import json
T=table().set_index('name')
for nm in ('camshape100','camshape200','camshape400','camshape800'):
    P=read(nm); r=json.load(open('results/%s.json'%nm)); print('\n',nm,T.objsense[nm].strip(),'listed primal',float(T.primalbound[nm]),'listed dual',float(T.dualbound[nm]),'my dual',r['new_dual'],'my point',r.get('new_primal'),'viol',r.get('viol'))
    mine=[float(l.split()[1]) for l in []]; S={l.split()[0]:float(l.split()[1]) for l in open('results/sol/%s.sol'%nm)}; m=np.array([S.get(v,0.) for v in P.vn[:P.n]])
    for k,z in readsol(nm).items():
        x=np.array(solx(P,z)); o=objective(P,x); a=np.array([activity(P,i,x) for i in range(P.m)]); vi=np.maximum(np.maximum(np.array(P.cl)-a,a-np.array(P.cu)),0); bv=np.maximum(np.maximum(np.array(P.lb)-x,x-np.array(P.ub)),0)
        print('  listed point',k,'objective %.12g'%o,'max row violation %.3e'%vi.max(),'rows violated >1e-12:',int((vi>1e-12).sum()),'sum %.3e'%vi.sum(),'bound violation %.1e'%bv.max(),'| exceeds my profile somewhere by %.3e'%(x-m).max(),'| better than my bound by %.3e'%(r['new_dual']-o if P.sense=='min' else o-r['new_dual']))
