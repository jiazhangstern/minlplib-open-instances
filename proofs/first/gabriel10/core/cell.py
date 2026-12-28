"""cell.py TAG SECONDS SEED THREADS IN CE MUST TARGET [ROW...]   ROW = F:ARC:lo:hi or N:ARC:lo:hi    merged model + first-delivery cuts; a result 'Infeasible' closes the cell for the target"""
from merged import *
KN=[int(v) for v in os.environ['KN'].split(',')] if 'KN' in os.environ else None
EXTRA=None
def offs(m):
    # OFF: files written by probe.py; the connections proved impossible for the target get no lots
    for fn in [f for f in os.environ.get('OFF','').split(',') if f]:
        for n in pickle.load(open(OUT+fn,'rb'))['off']:
            if ('N',n) in m.ix:
                for j in [('N',n),('F',n)]+[f for f in arc[n].values()]+[SW[f] for f in arc[n].values()]: m.ub[m.ix[j]]=0.
def run(tag,tl,seed,th,IN,CE,must,target,rows,rounds=12,quiet=False,**o):
    t0=time.time(); m=merged(IN,CE,must,target,rows,KN=KN); m.rows+=pickle.load(open(OUT+os.environ['TCUTS'],'rb')) if 'TCUTS' in os.environ else []; offs(m); nb=len(m.rows); pool=[]; pv=1e9; st=0
    for k in range(rounds):
        m.rows=m.rows[:nb]+pool; r=m.solve(900,lp=True)
        if r[3] is None or r[0]!='Optimal': return r[0],None,-1e30,0,'LP',time.time()-t0,None,m
        new=separate(r[3],m.ix,m.off); st=st+1 if pv-r[1]<1e-4 else 0; pv=r[1]; pool+=new
        if not new or st>2: break
    lhs=[sum(v*r[3][m.ix[j]] for j,v in c[1].items())-c[0] for c in pool[:len(pool)-len(new)]]; pool=[c for c,l in zip(pool,lhs) if l<.3]+pool[len(lhs):]; m.rows=m.rows[:nb]+pool
    if 'ALLT' in os.environ:
        ex=[]; have=set()
        for c in pool:
            ky=KEY.get(id(c))
            if ky and ky not in have:
                have.add(ky); z,d,al,be,rs=ky
                for t in range(TT):
                    if arc['T%d>%s'%(z,d)].get(t) is None: continue
                    ex.append(mkcut(z,d,t,al,be,m.off) if rs is None else rcut(z,d,t,al,be,rs,m.off))
        pool=ex; m.rows=m.rows[:nb]+pool
    if not quiet: print(tag,'LP %.6f'%pv,'rounds',k+1,'cuts',len(pool),'columns',len(m.ub),'rows',len(m.rows),'%.0fs'%(time.time()-t0),flush=True)
    if EXTRA is not None: EXTRA(m)      # rows and columns added after the first cuts
    if 'RELAXB' in os.environ:      # only the totals N and the static binaries are integer
        for j,i in m.ix.items():
            if not(isinstance(j,tuple) and j[0] in('N','st','zl')): m.it[i]=0
    r=m.solve(tl,seed,th,log=OUT+'cell_%s.log'%tag,**o); return r[0],(r[1] if r[3] is not None else None),r[2],m.h.getInfo().mip_node_count,'MIP',time.time()-t0,r[3],m
def parse(s): k,n,lo,hi=s.split(':'); return (float(lo),{(k,n):1.},float(hi))
if __name__=='__main__':
    a=sys.argv; sset=lambda s:set(range(NT)) if s=='all' else {int(v) for v in s.split(',') if v!='-'}; must=[{(int(z),d) for d in DD if (int(z),d) in VV} for z in a[7].split(',')] if a[7]!='-' else []; must+=[{(int(z),d) for d in DD if (int(z),d) in VV} for z in os.environ.get('MUST2','').split(',') if z]
    r=run(a[1],float(a[2]),int(a[3]),int(a[4]),sset(a[5]),sset(a[6]),must,None if a[8]=='-' else float(a[8]),[parse(s) for s in a[9:]]); print('CELL',' '.join(a[1:]),'->',r[0],'value',r[1],'bound %.6f'%r[2],'nodes',r[3],r[4],'%.0fs'%r[5],flush=True)
    if r[6] is not None and 'RELAXB' in os.environ: print(plan(r[7],r[6]))
    elif r[6] is not None: F=r[7].flows(r[6]); np.save(OUT+'cell_%s.npy'%a[1],np.array([F[j] for j in keep])); print(keepbest(F,a[1])); show(F); print([b for b in simulate(F)[1] if b[3]>1e-6])
