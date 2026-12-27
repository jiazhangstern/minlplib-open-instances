"""control of a proof made by pgrid.py, from the state file alone: the cells cover all pairs (T, S) once; in every cell and split the closed prefixes and the patterns form a complete binary tree (every 0/1 sequence has exactly one of them as
beginning); every closed prefix has a linear bound below CUT; every pattern lies in a group (common beginning) that is proved (Cutoff / Infeasible) or has a proved value, or is split by the next tank.   python work/covpg.py STATE.jsonl..."""
import sys,json
INF=999
def rng(lo,hi): return ([(0,lo-1)] if lo>0 else [])+[(k,k) for k in range(lo,hi+1)]+[(hi+1,INF)]
def tree(W,n):
    """W: set of 0/1 words; True if every word of length n has exactly one element of W as beginning"""
    if len(W)!=len(set(W)): return False
    S=set(W); st=['']; seen=0
    while st:
        w=st.pop()
        if w in S: seen+=1; continue
        if len(w)>=n: return False
        st+=[w+'0',w+'1']
    return seen==len(S)      # no element lies below another one
def check(fn):
    L=[json.loads(l) for l in open(fn)]; H=L[0]; cut=H['cut']; tanks=H['tanks']; E={}; R={}; fine=[sum(1 for l in L[1:] if l['k']=='leaf' and l['st']=='Optimal')]; used=set(); hrs=sum(r['t'] for r in L[1:])/3600; op=[]; ns=[0,0,0]
    for r in L[1:]:
        k=json.dumps([r['cell'],r['pats']]); (E if r['k']=='enum' else R)[k if r['k']=='enum' else (k,r['fine'])]=r
    def res(cell,full):
        """bound proved for one group by its own solves (first try, second try), None if none"""
        r=R.get((json.dumps([cell,full]),0)); b=[]
        for r,T in ((r,H['V']),(R.get((json.dumps([cell,full]),1)),H['fine'])):
            if r is None: continue
            assert r['V']==T and r['st'] in('Cutoff','Infeasible','Optimal','Time limit reached','Unclear'); used.add(json.dumps([cell,full]))
            if r['st']=='Infeasible': b.append(cut)
            elif r['st']=='Cutoff': assert r['ub']<=cut+.02; b.append(max(cut,r['ub']))
            elif r['st']=='Optimal': b.append(max(cut,r['ub']))
        return min(b) if b else None
    def ok(cell,pats):
        """proved upper bound below a cell or a complete pattern, None if open"""
        k=json.dumps([cell,pats]); d=len(pats); q=E.get(k)
        if q is None: op.append(k); return None
        assert len(q['periods'])==13 and q['periods']==sorted(q['periods'],reverse=H['rev']); assert tree([b for b,_ in q['leaves']+q['pruned']],13); assert all(len(b)==13 for b,_ in q['leaves']); assert all(x<cut for _,x in q['pruned']); ns[1]+=len(q['pruned']); m=cut; bad=0; memo={}
        for b,_ in q['leaves']:      # the best bound of a group that contains the pattern (its word begins with the word of the group), or the split by the next tank
            v=[]
            for i in range(14):
                p=b[:i]
                if p not in memo: memo[p]=res(cell,pats+[[tanks[d],p]])
                if memo[p] is not None: v.append(memo[p])
            if (not v or min(v)>cut+.02) and json.dumps([cell,pats+[[tanks[d],b]]]) in E:
                w=ok(cell,pats+[[tanks[d],b]]); ns[2]+=1
                if w is not None: v.append(w)
            if not v: bad+=1; op.append(b)
            else: m=max(m,min(v))
        ns[0]+=len(q['leaves']); return None if bad else m
    T0,T1,S0,S1=H['grid']; V={(T,S):ok([list(T),list(S)],[]) for T in rng(T0,T1) for S in rng(S0,S1)}; n=len(V)
    a=[v for v in V.values() if v is not None]; seeds=[r['seed'] for r in R.values()]
    print(fn,'case',H['n'],'thresholds',H['V'],'second try',H['fine'],'target',cut,'order',('last period first' if H['rev'] else 'first period first'),'| cells',n,'settled',len(a),'| patterns',ns[0],'in groups solved',len(used),'closed prefixes',ns[1],'split again',ns[2],'solves with a plan above the target',fine[0],'hours %.1f'%hrs,'seeds %d to %d'%(min(seeds),max(seeds)) if seeds else '','| open nodes',len(op),'| BOUND','%.4f'%max(a) if len(a)==n else 'not yet',flush=True); return V
if __name__=='__main__':
    for f in sys.argv[1:]: check(f)
