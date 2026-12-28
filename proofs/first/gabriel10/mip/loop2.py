"""loop2.py TAG TOTAL MIPTIME SEED THREADS E...|all: flow model + first-delivery cuts (+ contents of the tanks in env COMP) ; only the tanks E deliver"""
from fd import *
tag,TL,TM,seed,th=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); E=set(range(NT)) if sys.argv[6]=='all' else set(map(int,sys.argv[6:])); t0=time.time()
xb=np.load(OUT+'best_%s.npy'%NM); V={j:float(xb[j]) for j in keep}; XB,_=lagcheck(None,V); withu(XB); best=objective(P,xb); CE={int(a) for a in os.environ.get('COMP','').split(',') if a}
m=flowmodel(E); m=addcomp(m,CE&E,pair=True) if CE else m; addu(m,E); nb=len(m.rows); off=m.off; pool=[]; k=0
if 'TARGET' in os.environ: m.row(float(os.environ['TARGET']),{j:float(v) for j,v in P.g.items() if v},1e30); nb+=1
def chk(cs):
    bad=[c for c in cs if sum(v*XB.get(j,0.) for j,v in c[1].items())<c[0]-1e-6]
    if bad: print('   WARNING: %d cuts violated by the best point'%len(bad),str(bad[0])[:300],flush=True)
    return cs
def lpr(n):
    global pool,k; pv=1e9; st=0
    for i in range(n):
        m.rows=m.rows[:nb]+pool; r=m.solve(600,lp=True); k+=1
        if r[3] is None: print('LP',r[0]); return None
        new=chk(separate(r[3],m.ix,off)); st=st+1 if pv-r[1]<1e-4 else 0; pv=r[1]
        if i%4==0 or not new: print('LP',k,'value %.6f'%r[1],'cuts +%d pool %d'%(len(new),len(pool)),'%.0fs'%(time.time()-t0),flush=True)
        pool+=new
        if not new or st>=5: break
    lhs=[sum(v*r[3][m.ix[j]] for j,v in c[1].items())-c[0] for c in pool]; pool=[c for c,l in zip(pool,lhs) if l<.5]; return pv
print(NM,tag,'class',sorted(E),'contents',sorted(CE&E),'best %.6f'%best,'columns',len(m.ub),'rows',nb,flush=True); lpr(40)
while time.time()-t0<TL:
    m.rows=m.rows[:nb]+pool; r=m.solve(min(TM,TL-(time.time()-t0)+30),seed+k,th,log=OUT+'loop2_%s_%s.log'%(NM,tag)); k+=1
    print('MIP',r[0],'value',r[1] if r[3] is not None else None,'bound %.6f'%r[2],'nodes',m.h.getInfo().mip_node_count,'pool',len(pool),'%.0fs'%(time.time()-t0),flush=True)
    if r[3] is None: break
    F=m.flows(r[3]); bad=[b for b in simulate(F)[1] if b[3]>1e-6]; xs=r[3].copy(); np.save(OUT+'plan2_%s_%s.npy'%(NM,tag),np.array([F[j] for j in keep]))
    if not bad:
        print('   feasible',keepbest(F,tag),flush=True)
        if r[0]=='Optimal': print('CLASS SOLVED maximum %.6f bound %.6f %.0fs'%(r[1],r[2],time.time()-t0)); break
    X={**{f:F[f] for f in keep}}
    for f,b in SW.items(): X[b]=float(F[f]>1e-9)
    withu(X); xx=r[3].copy()
    for j,i in m.ix.items():
        if j in X: xx[i]=X[j]
    new=chk(separate(xx,m.ix,off))
    if not bad: TM*=2; continue
    print('   violated',bad[:7],'new cuts',len(new),flush=True); show(F); pool+=new
    if not new: print('   no new cut'); break
    lpr(4)
