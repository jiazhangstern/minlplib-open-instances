"""Rounding-safe check of a finished tree: verify_rig.py OUTDIR WORKERS     (as verify.py, with cert_rig.py; claimed loss cert_rig.CL; result in OUTDIR/verified_rig.jsonl)
Completeness of the tree: verify.tree_ok (exact fractions).  Ranges: chkin2.py 2.4 2.399 (rational arithmetic), for a larger loss than the claimed one."""
import json,multiprocessing as mp,os,sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))          # worker processes must find the verify.py of this folder, not another one
from verify import tree_ok
from prove3 import *
import cert_rig,cert_slow
def leaf(r):
    p=G['p']; nd=dec(r['node']); cert_slow.CAPR=1; t0=time.time(); ok,i=cert_rig.certify(p,nd,np.array(r['dual']) if r.get('dual') is not None else None,tl=float(os.environ.get('VTL','900'))); return r['id'],bool(ok),{k:i[k] for k in ('lb','why','maxerr','nodes') if k in i},time.time()-t0
if __name__=='__main__':
    out,nw=sys.argv[1],int(sys.argv[2]); R=[json.loads(l) for l in open(out+'/nodes.jsonl')]; p=Prob(2.4,17); print('claimed loss',float(cert_rig.CL),'ranges for 2.4; tree complete:',len(R),'nodes,',tree_ok(R,p),'closed',flush=True); L=[r for r in R if r['status']=='closed']; f=out+'/verified_rig.jsonl'; done=set()
    if os.path.exists(f): done={json.loads(l)[0] for l in open(f) if json.loads(l)[1]}
    L=[r for r in L if r['id'] not in done]; L.sort(key=lambda r:-(r.get('v') or 99.)); t0=time.time(); bad=[]; n=len(done); me=0.
    with mp.Pool(nw,initializer=init,initargs=(2.4,17,5000000)) as po, open(f,'a') as F:
        for x in po.imap_unordered(leaf,L):
            F.write(json.dumps(x)+'\n'); F.flush(); n+=1; me=max(me,x[2].get('maxerr',0.))
            if not x[1]: bad.append(x[0]); print('NOT confirmed',x,flush=True)
            if n%20==0: print(n,'checked, not confirmed',len(bad),'largest rounding-error bound of a box %.1e'%me,'%.0fs'%(time.time()-t0),flush=True)
    print('END confirmed',n-len(bad),'not confirmed',bad,'largest rounding-error bound of a box %.1e'%me,'%.0fs'%(time.time()-t0)); print('ALL CONFIRMED, ROUNDING-SAFE' if not bad else 'NOT COMPLETE')
