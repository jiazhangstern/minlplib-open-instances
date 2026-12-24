from chim import *; from ledger import rec; import re
E=[int(l.split()[1]) for l in open('runs/chidp.log') if l.startswith('EMIN')]; NM=['chimera_selby-c8-onc8-01','chimera_selby-c8-onc8-02','chimera_mgw-c8-507-onc8-01','chimera_mgw-c8-507-onc8-02']; assert len(E)==4
for nm,e in zip(NM,E):
    P,N,J,C,sg=ising(nm); D=2 if 'mgw' in nm else 20; opt=-C-Fr(e,D); X=[solx(P,d) for d in readsol(nm).values()]; b=max((x for x in X if violation(P,x)==0),key=lambda x:objective(P,x)); print(nm,'optimum',float(opt),'best listed point',objective(P,b)); assert abs(float(opt)-objective(P,b))<1e-9
    r=rec(nm,float(opt),'exact','Chimera C8 Ising ground state by exact min-plus dynamic program over all 2^32 row states (treewidth 32)',x=list(b),optimal=True); print('  ',r['listed_dual'],r['new_dual'],r['listed_primal'],r['closed'])
