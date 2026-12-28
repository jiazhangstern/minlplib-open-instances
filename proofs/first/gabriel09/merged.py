"""merged.py: time model (flows, modes, lots, first deliveries u, contents of the tanks CE) + static model (totals per arc, contents of all tanks in total), linked."""
from static import *
def merged(IN,CE,must=(),target=None,rows=(),KN=None):
    m=flowmodel(IN); CE=set(CE); m=(addgrp(m,CE,KN) if KN is not None else addcomp(m,CE,pair=True)) if CE else m; KN=sorted(set(KN)|{ini[z][0] for z in CE}) if KN is not None else list(range(ns)); GR_=[(i,[i]) for i in KN]+([('o',[i for i in range(ns) if i not in KN])] if len(KN)<ns else []); c1=GR_[0][0]; addu(m,IN); s=build(IN,must,None); nm={}
    for j,i in s.ix.items():
        nm[j]=('st',j) if not(isinstance(j,tuple) and j[0] in('F','N') and len(j)==2) else j
        m.var(nm[j],s.lb[i],s.ub[i],0.,s.it[i])
    for a,r,b in s.rows: m.row(a,{nm[j]:v for j,v in r.items()},b)
    A=[n for n in ARC if ('F',n) in s.ix]
    for n in A:
        d={f:1. for f in arc[n].values()}; d['F',n]=-1.; m.row(0.,d,0.); d={SW[f]:1. for f in arc[n].values()}; d['N',n]=-1.; m.row(0.,d,0.)
    for z,d in VV:
        if ('u',z,d) in s.ix: m.row(0.,{nm['u',z,d]:1.,('u',z,d,TT-1):-1.},0.)
    g_=lambda n,i: nm['g',n,i] if ('g',n,i) in s.ix else None
    for z in CE:
        zs=[ST[z,t] for t in range(TT)]; T='T%d'%z; inn=[n for n in A if DST[n]==T and SRC[n][0]=='T' and int(SRC[n][1:]) not in CE]; out=[n for n in A if SRC[n]==T and DST[n][0]=='T' and int(DST[n][1:]) not in CE]; pr=[n for n in A if SRC[n]==T and (DST[n][0]=='D' or int(DST[n][1:]) in CE)]
        a0=ini[z][0]
        def link(groups,arcs,first):
            for i,mem in GR_:
                d=defaultdict(float)
                for k in groups: d[k,i]+=1.
                for n in arcs:
                    for i_ in mem:
                        if g_(n,i_): d[g_(n,i_)]-=1.
                for f,c in first:
                    if c in mem: d[f]+=1.
                if d: m.row(0.,dict(d),0.)
        # period 0: transfers with constant composition do not appear in the R / O groups
        link([('R',w) for w in zs if (('R',w),c1) in m.ix],inn,[(arc[n][0],ini[int(SRC[n][1:])][0]) for n in inn if 0 in arc[n] and arc[n][0] not in m.off])
        link([('O',w) for w in zs if (('O',w),c1) in m.ix],out,[(arc[n][0],a0) for n in out if 0 in arc[n] and arc[n][0] not in m.off])
        for n in pr: link([('F',f) for f in arc[n].values() if (('F',f),c1) in m.ix],[n],[(arc[n][0],a0)] if 0 in arc[n] and (('F',arc[n][0]),c1) not in m.ix else [])
    for a,r,b in rows: m.row(a,r,b)
    if target is not None: m.row(target,{j:float(v) for j,v in P.g.items() if v},1e30)
    m.sm=s; m.nm=nm; return m
if __name__=='__main__':
    # check: known points
    KN_=[int(v) for v in os.environ['KN'].split(',')] if 'KN' in os.environ else None; IN={int(v) for v in sys.argv[1].split(',')}; CE=[int(v) for v in sys.argv[2].split(',') if v]
    pts=[OUT+'best_%s.npy'%NM]+(['../gab/x_8_13_1_238.137062.npy','../gab/e_8_13_1.npy'] if NM=='gabriel10' else [])
    for fn in pts:
        x=np.load(fn); V={j:float(x[j]) for j in keep}
        if not {dl[f] for f in dl if V[f]>1e-7}<=IN: print(fn,'other tanks deliver'); continue
        m=merged(IN,CE,KN=KN_); X,_=lagcheck(None,V); withu(X)
        for j,v in X.items():
            if j in m.ix: i=m.ix[j]; m.lb[i]=max(m.lb[i],v-1e-7); m.ub[i]=max(m.lb[i],min(m.ub[i],v+1e-7))
        t0=time.time(); r=m.solve(300,lp=True,presolve='off'); print(fn,total(V),r[:2],'columns',len(m.ub),'rows',len(m.rows),'%.1fs'%(time.time()-t0),flush=True)
    m=merged(IN,CE,KN=KN_); t0=time.time(); r=m.solve(500,lp=True); print('LP merged',r[:2],'%.1fs'%(time.time()-t0),flush=True)
