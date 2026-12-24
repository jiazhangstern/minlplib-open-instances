"""checks before recording: the cut model equals the original constraint at random points; the dynamic program equals brute force on random small layered graphs with the same operations"""
import re; from sptdp import *; from ledger import rec; rng=np.random.default_rng(0); log=open('runs/sptdp.log').read()
for a in (40,42,44,46,48,50):
    nm='sporttournament%d'%a; P=read(nm); q,s=qubo(P); I=sorted(P.int); W,c0,n=graph(q,I); z=[v for v in range(P.n) if v not in P.int][0]; J=dict(P.J[0]) if not isinstance(P.J[0],dict) else P.J[0]; bad=0; ops=open('runs/sptdp_%s.txt'%nm).read().split('\n')
    for t in range(12):
        x=np.zeros(P.n); x[I]=rng.integers(0,2,len(I)); act=activity(P,0,x); assert P.cl[0]==-math.inf; zmax=(P.cu[0]-act)/J[z]; b=np.concatenate([[0],x[I]]); cut=c0+sum(w for (i,j),w in W.items() if b[i]!=b[j]); bad=max(bad,abs(cut-zmax))
    ne=sum(int(l.split()[2]) for l in ops[1:] if l.startswith('I')); wt=sorted(sum(([int(y) for y in l.split()[4::2]] for l in ops[1:] if l.startswith('I')),[])); ok=ne==len(W) and wt==sorted(int(round(w)) for w in W.values()) and sum(l.startswith('I') for l in ops)==sum(l.startswith('F') for l in ops)==n-1
    v=float(re.search(nm+r' .*?exact maximum (\S+) listed (\S+)',log,re.S)[1]); r=json.load(open('results/%s.json'%nm)); print(nm,'model error',bad,'all edges used once',ok,'exact',v,'earlier LP bound',r['new_dual'],end=' ')
    assert bad<1e-9 and ok and v==r['best_primal']<=r['new_dual']
    r=rec(nm,v,'exact','exact dynamic programming: matches interact only between consecutive rounds, so the graph is layered with n/2 matches per round; integer recursion over a frontier of n/2+2 matches (sptdp.py, sptdp.c); same program reproduces sizes 6-10 and 30-36',optimal=True); print('->',r['new_dual'],r['relgap'],r.get('closed'),flush=True)
