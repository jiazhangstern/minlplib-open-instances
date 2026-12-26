"""python z/chkp.py file workers : replays a proof by pieces (z/pc.py) in exact rational arithmetic, no solver.
(1) the root piece is the box given by the limits in the model file; (2) both children of a split cover their parent: x_j<=m and x_j>=m; (3) in every piece each step uses only ranges proved before it in that piece or its ancestors;
(4) each step follows exactly from its multipliers (chk.step); (5) every piece without children ends in a contradiction or an emptied range; (6) no piece is waiting."""
import sys,pickle,time,multiprocessing as mp; import numpy as np; import chk
if __name__=='__main__':
    f,NW=sys.argv[1],int(sys.argv[2]); t0=time.time(); m=chk.setup(f); D=chk.D; bv=chk.bv; pos={int(j):i for i,j in enumerate(bv)}; N=D['nodes']; END={}; order=tree=leaf=0; off={}; k=0
    for p in sorted(N): off[p]=k; k+=len(N[p]['ev'])
    for p in sorted(N,key=lambda q:(len(q),q)):
        n=N[p]
        if p=='': P,Q=chk.lo0[bv].copy(),chk.hi0[bv].copy(); tree+=n['cut'] is not None
        else:
            j,m_=N[p[:-1]]['split']; cj,cs,cm=n['cut']; tree+=not (cj==j and cm==m_ and cs==(-1 if p[-1]=='0' else 1)); P,Q=(q.copy() for q in END[p[:-1]]); i=pos[j]
            if p[-1]=='0': Q[i]=min(Q[i],m_)
            else: P[i]=max(P[i],m_)
        prev=None; emp=False
        for l,u,e in n['ev']:
            if e[0]=='emp': i=pos[e[1]]; emp=prev is not None and prev[0]=='shv' and prev[1:4]==e[1:4] and bool(P[i]>=Q[i]); prev=e; continue
            P1,Q1=P,Q; i=pos.get(int(e[1]),0)
            if e[0]=='shv': P1,Q1=P.copy(),Q.copy(); (Q1.__setitem__(i,min(Q1[i],e[3])) if e[2]>0 else P1.__setitem__(i,max(P1[i],e[3])))
            order+=not ((l<=P1).all() and (u>=Q1).all())
            if e[0] in ('rng','shv'): (P.__setitem__(i,max(P[i],e[3])) if e[2]>0 else Q.__setitem__(i,min(Q[i],e[3])))
            prev=e
        END[p]=(P,Q)
        if 'split' in n: tree+=not (p+'0' in N and p+'1' in N) if not D['todo'] else 0
        else: leaf+=not (n['closed'] and (emp or (prev is not None and prev[0]=='inf')))
    with mp.get_context('spawn').Pool(NW,chk.setup,(f,)) as pool: R=pool.map(chk.step,range(m),chunksize=8)
    fl=[q for q in R if not q[1]]; sm=lambda t:min([q[3] for q in R if q[2]==t] or [0]); ok='' in N and not (order or tree or leaf or fl or D['todo'])
    print('CHECKP',D['name'],'limit %.8f = listed*(1%+.0e)'%(D['lim'],D['fac']),'pieces',len(N),'leaves',sum('split' not in n for n in N.values()),'steps',m,{t:sum(q[2]==t for q in R) for t in ('range','shave','contradiction')},'failed steps',len(fl),fl[:3],'order',order,'tree',tree,'leaves not closed',leaf,'waiting',len(D['todo']),'smallest margins: range %.0e shave %.0e contradiction %.0e'%(sm('range'),sm('shave'),sm('contradiction')),'=>','PROVED: no solution under the limit' if ok else 'not proved','%.0fs'%(time.time()-t0))
