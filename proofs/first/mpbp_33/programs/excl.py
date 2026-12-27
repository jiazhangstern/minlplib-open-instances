"""control on the ORIGINAL model: for every tank b and period t and every pair (transfer into b, transfer out of b) in t there is a linear row that forbids both transfers at once (all other binaries of the row at their most favourable value).
python work/excl.py NN"""
import sys,math; sys.path[:0]=['work','.']
import nl
import pgrid as G
n=sys.argv[1]; cm=G.getcm(n); P=nl.read('mpbp_'+n); B={a[4] for a in cm.arcs}; print('integer variables listed as',type(P.int).__name__,len(P.int)); assert all(P.lb[j]==0 and P.ub[j]==1 and j in set(P.int) for j in B)
con0=lambda e: e is None or (e[0]=='n' and float(e[1])==0)      # no nonlinear part
rows=[(k,{j:c for j,c in P.J[k].items() if c}) for k in range(P.m) if con0(P.con[k])]; rows=[(k,r) for k,r in rows if r and all(j in B for j in r)]; RW=dict(rows); by={}
for k,r in rows:
    for j in r: by.setdefault(j,set()).add(k)
def forb(i,o):
    for k in by.get(i,set())&by.get(o,set()):
        r=RW[k]; mn=r[i]+r[o]+sum(min(0,c) for j,c in r.items() if j not in(i,o)); mx=r[i]+r[o]+sum(max(0,c) for j,c in r.items() if j not in(i,o))
        if mn>P.cu[k]+1e-9 or mx<P.cl[k]-1e-9: return True
    return False
tanks=sorted({a[2] for a in cm.arcs if a[2] in cm.B}); bad=ok=0
for b in tanks:
    for t in sorted({a[3] for a in cm.arcs}):
        In=[a[4] for a in cm.arcs if a[2]==b and a[3]==t]; Out=[a[4] for a in cm.arcs if a[1]==b and a[3]==t]
        for i in In:
            for o in Out:
                if forb(i,o): ok+=1
                else: bad+=1
print('mpbp_'+n,'tanks',tanks,'binary rows',len(rows),'pairs (in, out) forbidden by a row',ok,'not forbidden',bad)
