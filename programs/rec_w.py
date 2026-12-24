"""record decomposition results; safe to rerun (keeps the better bound)"""
from ledger import *; from show import *; import json,os,re,numpy as np
def best(nm): P=read(nm); X=min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)); return P,X,objective(P,X)
def old(nm): f='results/%s.json'%nm; return json.load(open(f)).get('new_dual') if os.path.exists(f) else None
hw='Lagrangian decomposition over time periods: prices on the tank levels shared by consecutive periods and on the total-inflow row; each period solved globally by SCIP and its dual bound summed (wnolag.py)%s. Solver tolerances 1e-7.'
for T in ('06','09','12','18','24'):
    nm='waterno2_'+T; c=[]; f='runs/wnolag_%s.npz'%nm
    if os.path.exists(f): c.append((float(np.load(f)['b']),''))
    f='runs/wnodp_%s.log'%T
    if os.path.exists(f): c+=[(float(m),'; then cells on the tank levels with a lazy shortest path (wnodp.py)') for m in re.findall(r'bound ([\d.]+)',open(f).read())]
    if not c: continue
    b,ex=max(c); P,X,o=best(nm); assert b<=o*(1+1e-9)
    if old(nm) is None or b>float(old(nm))+1e-6: r=rec(nm,b,'solver',hw%ex,primal=o,x=X); print(nm,b,o,'gap %.2f%%'%(100*(o-b)/o))
hg='Scenario decomposition: master MILP over the 38 design binaries; each scenario solved globally by SCIP; cuts th_s >= v - pi.y valid for every design plus integer cuts at visited designs (gasdec.py, checked by gaschk.py). Solver tolerances 1e-7.'
for S in ('16','81'):
    nm='gasprod_sarawak'+S; t=open('runs/gasdec%s.log'%S).read() if os.path.exists('runs/gasdec%s.log'%S) else ''; m=re.findall(r'LB (-[\d.]+)',t)
    if not m: continue
    b=float(re.findall(r'FINAL \S+ bound (-[\d.]+)',t)[0]) if 'FINAL' in t else float(m[-1]); P,X,o=best(nm)
    lv=json.load(open('live_bounds.json'))[nm]['duals']; lv=max(float(d['bound']) for d in lv if float(d['bound'])<=o*(1-1e-9))
    if b>lv and (old(nm) is None or b>float(old(nm))+1e-6): rec(nm,b,'solver',hg,primal=o,x=X,optimal=(o-b)/abs(o)<=1e-4); print(nm,b,o,'rel gap %.1e'%((o-b)/abs(o)),'best live',lv)
