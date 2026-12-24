"""combine cell results of mpc.py: python cov.py NN 'glob,glob' ['glob,glob' ...]; one argument = one complete pass.  -r records.
cells are boxes in (T,S,D) = numbers of all transfers, fillings from supplies, deliveries; a cell split further by the supply event that is served twice counts when all events are present"""
import sys,re,glob; sys.path[:0]=['work','.']
from record import *
def cells(n,g):
    from mpc import CM
    cm=CM('mpbp_'+n); EV={(cm.S.index(s) if False else s,t) for s in cm.S for t in range(cm.T) if cm.D.sup[s,t]>0}; C=[]; X={}
    for f in sorted({f for g_ in g.split(',') for f in glob.glob(g_)}):
        for l in open(f):
            m=re.match(r"RESULT mpbp_%s (\w+) bound (\S+) best known (\S+) .*?(\[.*\])"%n,l)
            if not m: continue
            st,ub,bk,o=m.group(1),float(m.group(2)),float(m.group(3)),m.group(4); fx=re.search(r"fix=([^']*)",o); box=dict(T=(0,9999),S=(0,9999),D=(0,9999)); ex=None
            for q in (fx.group(1).split(',') if fx else []):
                k,lo,hi=q.split(':'); 
                if k in box: box[k]=(int(lo),int(hi))
                else: ex=(tuple(map(int,k.split('_')[1:])),int(lo),int(hi)); assert k[0]=='S' and lo==hi=='2'
            v=bk-5e-5*abs(bk) if st=='infeasible' else ub; assert st in('infeasible','optimal','timelimit'),(f,st); key=(box['T'],box['S'],box['D'])
            if ex: X.setdefault(key,{}).setdefault(ex[0],[]).append(v)
            else: C.append((key,v))
    for key,d in X.items():
        if set(d)==EV and key[1]==(len(EV)+1,)*2: C.append((key,max(min(v) for v in d.values())))
    return C
def cover(n,g,best):
    from mpc import CM
    cm=CM('mpbp_'+n); s0=sum(cm.D.sup[s,t]>0 for s in cm.S for t in range(cm.T)); d0=sum(cm.P.lb[j]>0 for d in cm.Dn for t in range(cm.T) for j in cm.D.ext.get((d,t),[]))     # each of these needs at least one transfer (rows of the model)
    C=cells(n,g); mx=best; worst=None; unc=[]
    for T in list(range(0,131))+[9999]:
        c1=[c for c in C if c[0][0][0]<=T<=c[0][0][1]]
        for S in (range(s0,T+1) if T<9999 else (s0,)):
            c2=[c for c in c1 if c[0][1][0]<=S<=c[0][1][1]]
            for D in (range(d0,T-S+1) if T<9999 else (d0,)):
                v=min([c[1] for c in c2 if c[0][2][0]<=D<=c[0][2][1]],default=1e99)
                if v>1e98: unc.append((T,S,D))
                elif v>mx: mx=v; worst=(T,S,D)
    return (mx if not unc else 1e99),mx,worst,unc[:6],len(C)
if __name__=='__main__':
    a=[v for v in sys.argv[1:] if v!='-r']; n=a[0]; nm='mpbp_'+n; best=float(open('work/sol/'+nm+'.sol').readline().split()[1]); R=[cover(n,g,best) for g in a[1:]]
    for r in R: print(nm,'best %.6f'%best,'pass bound %.4f'%r[0] if r[0]<1e98 else 'incomplete','max so far %.4f'%r[1],'gap %.2e'%((r[1]-best)/abs(best)),'worst cell',r[2],'uncovered',r[3],'cells',r[4])
    if '-r' in sys.argv:
        fin=sorted(r[0] for r in R if r[0]<1e98); d=fin[0]; k=max(r[4] for r in R if r[0]<1e98)
        how='mixed-integer reformulation of the multiperiod blending model by source commodities (quality limits become linear), with a rule that a transfer which could take place one period earlier at equal cost must do so. The problem was split by the numbers of transfers, fillings and deliveries; every part was solved separately by SCIP 10 and the bound is the largest over all parts (%d parts, all counts covered)'%k
        chk='the reformulation and the earlier-transfer rule reproduce the optima of the six instances solved before; every point re-evaluated on the original model; '+('%d complete passes with different random seeds, bounds %s; '%(len(fin),', '.join('%.4f'%b for b in fin)) if len(fin)>1 else 'one seed per part so far; ')+'SCIP tolerance 1e-6'
        rec(nm,d,'solver',how,chk)
