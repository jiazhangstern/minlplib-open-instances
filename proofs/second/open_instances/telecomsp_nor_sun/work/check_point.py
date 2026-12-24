"""evaluates stored points on the ORIGINAL model with the plain .nl reader nl.py: python work/check_point.py NAME...
prints objective value, largest violation of any row, bound or integrality, and the recorded dual bound with the relative gap"""
import sys,os,json; sys.path[:0]=['.']
from show import *
for n in sys.argv[1:]:
    P=read(n); L=[(f,d) for f,d in readsol(n).items()]
    for f in ('results/sol/%s.sol'%n,'work/sol/%s.sol'%n):
        if os.path.exists(f): L.append((f,{l.split()[0]:float(l.split()[1]) for l in open(f) if len(l.split())>=2}))
    r=json.load(open('results/%s.json'%n)) if os.path.exists('results/%s.json'%n) else {}
    for f,d in L:
        x=solx(P,d); o=float(objective(P,x)); it=max((abs(x[j]-round(x[j])) for j in P.int),default=0.); b=r.get('new_dual')
        print(n,'|',f,'| value %.10g'%o,'| violation %.1e'%violation(P,x),'| integrality %.1e'%it,'| dual bound',b,'| relative gap',None if b is None else '%.3e'%(abs(o-b)/max(1e-12,min(abs(o),abs(b)))))
