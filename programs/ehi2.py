from ehi import *; import subprocess,random; from ledger import rec
def dp(nv,cls,f='runs/t.cnf'): open(f,'w').write('%d %d\n'%(nv,len(cls))+'\n'.join(' '.join(map(str,[len(c)]+list(c))) for c in cls)); return subprocess.run(['./dpll',f],capture_output=True,text=True).stdout.split()
rng=random.Random(1); bad=0                    # DPLL vs brute force on small random formulas near the threshold
for t in range(150):
    n=rng.randint(5,11); C=[[2*v+rng.randint(0,1) for v in rng.sample(range(n),3)] for _ in range(int(4.3*n))]; o=dp(n,C); s=any(all(any((x>>(l>>1)&1)==(l&1) for l in c) for c in C) for x in range(1<<n)); bad+=(o[0]=='SAT')!=s
    if o[0]=='SAT': m=list(map(int,o[3:])); bad+=not all(any(m[l>>1]==(l&1) for l in c) for c in C)
print('DPLL vs brute force mismatches',bad,'of 150'); assert bad==0
for nm in sys.argv[1:]:
    P,G,C=load(nm); par,find,multi,one=recover(G,C); cl=defaultdict(dict)
    for k in par: r,s=find(k); cl[r][k]=s
    V=list(cl); side=[{} for _ in G]             # side[g][v][value] in {0,1}
    for v,r in enumerate(V):
        for k,s in cl[r].items(): g=k[0]; assert v not in side[g]; side[g][v]=[(0 if a in k[1] else 1)^s for a in range(len(G[g]))]
    assert all(len(s)==3 for s in side)
    # (1) every pair of groups that share v conflicts whenever the sides on v differ
    mem=[[g for g in range(len(G)) if v in side[g]] for v in range(len(V))]; chk=0
    for v,M in enumerate(mem):
        for g,h in itertools.combinations(M,2):
            S=C[g,h]
            for i,a in enumerate(side[g][v]):
                for j,b in enumerate(side[h][v]): chk+=1; assert a==b or (i,j) in S
    kmin=min(map(len,mem))
    # (2) formula: each group allows only the side-triples of its values
    cls=[]
    for g in range(len(G)):
        vs=sorted(side[g]); ok={tuple(side[g][v][a] for v in vs) for a in range(len(G[g]))}
        for t in itertools.product((0,1),repeat=3):
            if t not in ok: cls.append([2*v+(1-b) for v,b in zip(vs,t)])
    o=dp(len(V),cls,'runs/%s.cnf'%nm); print(nm,'variables',len(V),'clauses',len(cls),'split-implies-conflict checks',chk,'min occurrences',kmin,'formula',o[:3],flush=True)
    if o[0]=='UNSAT':
        lb=kmin-1; x=min([solx(P,d) for d in readsol(nm).values()],key=lambda x:objective(P,x)); assert violation(P,x)==0 and lb<=objective(P,x)
        r=rec(nm,float(lb),'exact','hidden 3-SAT structure: formula is unsatisfiable (complete DPLL, %s nodes), so some Boolean variable is split over its >=%d groups, giving >= %d conflicting pairs'%(o[2],kmin,lb),x=list(x),optimal=lb==objective(P,x)); print('  ',{k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','closed')})
