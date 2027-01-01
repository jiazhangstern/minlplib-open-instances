"""coverage of the tree proofs of ctree.py, written without its functions.  python work/covct.py T0 T1 FILES... (.jsonl or .jsonl.xz)
Every range of the number T of transfers (0..T0-1, T0, .., T1, >=T1+1) needs a tree whose root is closed: a node is closed by a record 'Cutoff' with bound <= CUT+.02 or 'Infeasible' for exactly this path, or by one question both of whose answers are closed."""
import sys,json,lzma
sys.setrecursionlimit(10000); T0,T1=int(sys.argv[1]),int(sys.argv[2]); need=[(0,T0-1)]+[(t,t) for t in range(T0,T1+1)]+[(T1+1,999)]; res={}
for fn in sys.argv[3:]:
    L=[json.loads(l) for l in (lzma.open(fn,'rt') if fn.endswith('.xz') else open(fn))]; cut=L[0]['cut']; D={}
    for r in L[1:]:
        if r['st']=='Infeasible' or r['st']=='Cutoff' and r['ub']<=cut+.02: D.setdefault(tuple(r['T']),{})[frozenset(r['p'].split())]=r
    for T in need:
        d=D.get(T,{}); Q={}          # questions that occur, seen from the closed paths
        budget=[200000]
        def closed(path,left):
            """path = answers so far, left = closed paths that extend it"""
            if path in d: return [path],None
            if not left: return None,path
            N={}          # questions of the closed paths below, the most frequent first (a question replaced later may have left closed parts behind: they are not used)
            for l in left:
                for a in l-path: N.setdefault(a.rsplit('=',1)[0],[0,set()]); e=N[a.rsplit('=',1)[0]]; e[0]+=1; e[1].add(a[-1])
            deep=None
            for k in sorted([k for k,e in N.items() if e[1]=={'0','1'}],key=lambda k:(-N[k][0],k)):
                if budget[0]<=0: break
                budget[0]-=1; u=[]
                for c in '01':
                    a=k+'='+c; r,o=closed(path|{a},[l for l in left if a in l])
                    if r is None: deep=deep if deep and len(deep)>=len(o) else o; break
                    u+=r
                else: return u,None
            if deep: return None,deep
            return None,path
        u,o=closed(frozenset(),list(d))
        if u:
            b=max(d[s]['ub'] if d[s]['st']=='Cutoff' else cut for s in u); res.setdefault(T,[]).append(b); S=[d[s]['seed'] for s in u]
            print('  %s T %s closed by %d nodes (infeasible %d), at most %d answers, largest bound %.4f, %.2f h, seeds %d to %d'%(fn,T,len(u),sum(d[s]['st']!='Cutoff' for s in u),max(map(len,u)),b,sum(d[s]['t'] for s in u)/3600,min(S),max(S)))
        else: print('  %s T %s OPEN (%d nodes closed)'%(fn,T,len(d)),'deepest open node',' '.join(sorted(o))[:300] if o else '')
miss=[T for T in need if T not in res]; print('BOUND %.4f'%max(min(v) for v in res.values()) if not miss else 'NOT COMPLETE, open %s'%miss,'| number of proofs per T',{T:len(v) for T,v in res.items()})
