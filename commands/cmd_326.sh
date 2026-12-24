# recorded: autocorr_bern60-45
cd .; .venv/bin/python -W ignore - <<'E' | grep -v ^first
import json,numpy as np; from wno import *; from nl import activity; from ledger import rec
nm='autocorr_bern60-45'; P=read(nm); b=np.load('runs/acbest_%s.npy'%nm).astype(float); o=[j for j in range(len(P.vn)) if j not in P.int]; assert len(o)==1 and P.m==1 and P.g=={o[0]:1.0} or print('structure',o,P.g); co=P.J[0][o[0]]; ints=[j for j in range(len(P.vn)) if j!=o[0]]; best=None
for y in ((1+b)/2,(1-b)/2):
    x=np.zeros(len(P.vn)); x[ints]=y; a=activity(P,0,list(x)); rhs=P.cu[0] if np.isfinite(P.cu[0]) else P.cl[0]; x[o[0]]=(rhs-a)/co; print('objective',objective(P,list(x)),'violation',violation(P,list(x)),'row',P.cl[0],P.cu[0],'coef',co); best=x if best is None or x[o[0]]<best[o[0]] else best
assert abs(objective(P,list(best))+480656)<1e-6 and violation(P,list(best))<1e-6
r=rec(nm,-480656.0,'numeric-cert','complete search over all sign sequences (symmetry removed), spins fixed from the middle outwards; partial sequences dropped only when a sum-of-squares certificate (all original terms, residual charged, margin 0.5) puts them above -480656; 1.8e12 partial sequences tested, 150,434,025 left with 48 of 60 spins fixed, 4,402 with 54; these completed and evaluated in integers: lowest value -480656, reached once',x=list(best),optimal=True); print(r['new_dual'],r.get('new_primal'),r['relgap'],r['optimal'],r['closed'])
E
grep -n "autocorr_bern55-41" labels.py | cut -c1-260
