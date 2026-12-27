"""second, simple coverage check of a pgrid state, independent of covpg.py: for every pair (T, S) and each of the 2^13 sets of delivery periods of the first tank look for evidence: a closed prefix (linear bound < target), a proved group
(prefix), or a split by the next tank, where the same is done for its 2^13 sets.  python work/brute.py STATE.jsonl [STATE2.jsonl: compares the listings]"""
import sys,json
def load(fn):
    L=[json.loads(l) for l in open(fn)]; H=L[0]; P={}; G={}; E={}
    for r in L[1:]:
        k=json.dumps([r['cell'],r['pats'] if r['k']=='enum' else r['pats'][:-1]])
        if r['k']=='enum': E[k]=r; P[k]={b for b,v in r['pruned'] if v<H['cut']}
        elif r['st']=='Infeasible' or r['st']=='Cutoff' and r['ub']<=H['cut']+.02: G.setdefault(k,{}); w=r['pats'][-1][1]; G[k][w]=max(H['cut'],r['ub'] if r['st']=='Cutoff' else H['cut'])
    return H,P,G,E
def run(fn):
    H,P,G,E=load(fn); T0,T1,S0,S1=H['grid']; W=[format(i,'013b') for i in range(1<<13)]; mx=[0.]; cnt={'closed prefix':0,'proved group':0,'split':0}; bad=[]
    def cov(cell,pats,top):
        k=json.dumps([cell,pats]); p=P.get(k); g=G.get(k,{})
        if p is None: return False
        good=True
        for w in W:
            pre=[w[:i] for i in range(14)]; v=[g[q] for q in pre if q in g]
            if any(q in p for q in pre): c='closed prefix'
            elif v: c='proved group'; mx[0]=max(mx[0],min(v))
            elif len(pats)+1<len(H['tanks']) and cov(cell,pats+[[H['tanks'][len(pats)],w]],False): c='split'
            else: good=False; bad.append((cell,pats,w)); break
            if top: cnt[c]+=1
        return good
    ran=lambda a,b:([[0,a-1]]+[[i,i] for i in range(a,b+1)]+[[b+1,999]]); n=0
    for T in ran(T0,T1):
        for S in ran(S0,S1): n+=cov([T,S],[],True)
    print(fn,'pairs covered',n,'of',(T1-T0+3)*(S1-S0+3),'patterns looked up',sum(cnt.values()),cnt,'not covered',len(bad),'largest proven value %.4f'%mx[0],flush=True); return E
if __name__=='__main__':
    X=[run(f) for f in sys.argv[1:]]
    if len(X)==2:
        a,b=X; k=[q for q in a if q in b]; same=sum([x for x,_ in a[q]['leaves']]==[x for x,_ in b[q]['leaves']] and [x for x,_ in a[q]['pruned']]==[x for x,_ in b[q]['pruned']] for q in k); print('listings made in both',len(k),'identical',same,'largest difference of a linear bound %.3f'%max(abs(u-v) for q in k for (x,u),(y,v) in zip(a[q]['leaves']+a[q]['pruned'],b[q]['leaves']+b[q]['pruned']) if x==y))
