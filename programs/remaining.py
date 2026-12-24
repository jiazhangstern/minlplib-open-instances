"""list the still-open instances with size, listed values, our best dual, and degrees of freedom"""
import json,os,sys; from common import table; from nl import *; import numpy as np
T=table().set_index('name'); out=[]
import glob; opn=json.load(open('open.json')) if os.path.exists('open.json') else None
def rg(p,d): return abs(p-d)/max(1e-9,abs(p)) if p==p and d==d and abs(d)<1e29 else np.inf
for n in T.index:
    p,d=T.primalbound[n],T.dualbound[n]
    if T.convex[n]==True or not rg(p,d)>1e-4: continue
    f='results/%s.json'%n; r=json.load(open(f)) if os.path.exists(f) else {}
    if r.get('closed') or r.get('optimal') or r.get('infeasible') or (r.get('relgap') is not None and r['relgap']<=1e-4): continue
    dd=r.get('new_dual'); out.append((n,int(T.nvars[n]),int(T.ncons[n]),p,d,dd,rg(p,dd if dd is not None else d),r.get('cls','')))
out.sort(key=lambda t:t[6]); print(len(out))
for t in out:
    if t[1]<=int(sys.argv[1]): print('%-26s n%5d m%5d p %.7g d %.7g ours %s gap %.3g %s'%(t[0],t[1],t[2],t[3],t[4],'%.7g'%t[5] if t[5] is not None else '-',t[6],t[7]))
