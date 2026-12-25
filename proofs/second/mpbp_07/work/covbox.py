"""checks a finished or running partition of grid_box.py from its tree and its logs only: python covbox.py NN [globs of the logs, separated by commas] [-r]
1. every split replaces a part by parts that differ in one count and cover its whole range; 2. the bound of a leaf is taken from the log whose options are exactly the box of the leaf or of a part above it"""
import sys,json,re,glob,ast; sys.path[:0]=['work','.']
def check(n,globs=None):
    t=json.load(open('runs/treebox_%s.json'%n)); best=float(open('work/sol/mpbp_%s.sol'%n).readline().split()[1]); C={c['id']:c for c in t['cells']}; ch={}
    for c in t['cells'][1:]: ch.setdefault(c['par'],[]).append(c)
    V={}
    for f in [q for g in (globs or 'runs/B%s_*.log'%n).split(',') for q in glob.glob(g)]:
        for l in open(f):
            m=re.match(r"RESULT mpbp_%s (\w+) bound (\S+) best known (\S+) .*?(\[.*\])"%n,l)
            if m:
                assert m.group(1) in('infeasible','optimal','timelimit','duallimit'); bk=float(m.group(3)); v=bk-5e-5*abs(bk) if m.group(1)=='infeasible' else float(m.group(2)); o=[o for o in ast.literal_eval(m.group(4)) if o.startswith('fix=')]; assert len(o)==1; k=tuple(sorted(o[0][4:].split(','))); V[k]=min(v,V.get(k,1e99))
    root=t['cells'][0]; assert all(v==[0,9999] for v in root['box'].values()); worst=(-1e99,None); leaves=0; st=[(root,1e99)]
    while st:
        c,v=st.pop(); v=min(v,V.get(tuple(sorted('%s:%d:%d'%(d,*b) for d,b in c['box'].items() if b!=[0,9999])),1e99)); K=ch.get(c['id'],[])
        if K:
            d=[d for d in c['box'] if any(k['box'][d]!=c['box'][d] for k in K)]; assert len(d)==1 and all(k['box'][e]==c['box'][e] for k in K for e in c['box'] if e!=d[0]); lo_=c['box'][d[0]][0]; K=[k for k in K if k['box'][d[0]][1]>=lo_]; R=sorted(k['box'][d[0]] for k in K); assert R[0][0]==c['box'][d[0]][0] and R[-1][1]==c['box'][d[0]][1] and all(a[1]+1==b[0] for a,b in zip(R,R[1:])),(c['id'],R); st+=[(k,v) for k in K]
        else: leaves+=1; worst=max(worst,(v,c['id']))
    return best,max(best,worst[0]),worst[1],leaves
if __name__=='__main__':
    n=sys.argv[1]; G=[a for a in sys.argv[2:] if a!='-r']; b,u,w,k=check(n,G[0] if G else None); print('mpbp_'+n,'best %.6f'%b,'bound over all parts %s'%('%.4f'%u if u<1e98 else 'incomplete'),'gap %.2e'%((u-b)/abs(b)),'worst part',w,'parts',k,'every split is a complete partition')
    if '-r' in sys.argv and u<1e98:
        from record import *; r=json.load(open('results/mpbp_%s.json'%n)); how='mixed-integer reformulation of the multiperiod blending model by source commodities (quality limits become linear), with a rule that a transfer which could take place one period earlier at equal cost must do so. Split by the numbers of transfers, fillings and deliveries, in total and up to given periods; each part solved separately by SCIP 10, bound = largest over all parts (%d parts; the partition is checked from the logs)'%k
        if u<r['new_dual']: rec('mpbp_'+n,u,'solver',how,'the reformulation and the earlier-transfer rule reproduce the optima of the six instances solved before; every point re-evaluated on the original model; one seed per part so far; SCIP tolerance 1e-6')
