"""Instances still open against the best live bound AND not closed in the ledger, with the gap from the best bound known (live or mine)."""
import json,glob,sys; from common import *
L=json.load(open('live_bounds.json')); T=table().set_index('name'); R={}
for f in glob.glob('results/*.json'):
    if not f.endswith('.cert.json'): r=json.load(open(f)); R[r.get('name')]=r
yes=lambda r,k:str(r.get(k)).lower()=='true'; out=[]
for n,v in L.items():
    r=R.get(n,{}); g=r.get('relgap')
    if v['closed_by_best_single'] or yes(r,'closed') or yes(r,'optimal') or yes(r,'infeasible') or (g not in(None,'None') and float(g)<=1e-4): continue
    s=1 if T.objsense[n].strip()=='min' else -1; D=[float(d['bound']) for d in v['duals'] if d['bound']!='nan']+([float(r['new_dual'])] if r.get('new_dual') not in(None,'None') else []); D=[d for d in D if np.isfinite(d)]
    P=[p for p in v['primals'] if np.isfinite(p)]+([float(r['new_primal'])] if r.get('new_primal') not in(None,'None') and float(r.get('viol') or 0)<=1e-6 else []); d=max(D,key=lambda x:s*x) if D else None; p=min(P,key=lambda x:s*x) if P else None
    gap=abs(p-d)/max(1e-9,min(abs(p),abs(d))) if d is not None and p is not None else float('inf'); mine=r.get('new_dual') not in(None,'None') and d==float(r['new_dual'])
    out.append((n,int(T.nvars[n]),int(T.ncons[n]),str(T.probtype[n]).strip(),d,p,gap,'mine' if mine else 'live','touched' if r else 'untouched'))
if __name__=='__main__':
    print(len(out),'really open'); from collections import Counter; print(Counter((o[8],o[7]) for o in out))
    k=sys.argv[1] if len(sys.argv)>1 else 'gap'; out.sort(key=(lambda o:o[1]) if k=='size' else (lambda o:o[6]))
    for o in out: print('%-34s n%-6d m%-6d %-7s dual %-13.8g primal %-13.8g gap %-8.2e %s %s'%(o[0],o[1],o[2],o[3],o[4] if o[4] is not None else float('nan'),o[5] if o[5] is not None else float('nan'),o[6],o[7],o[8]))
