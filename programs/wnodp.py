"""waterno2_T: priced period problems + cells on the tank levels.  State at each period boundary = 3 levels, covered by boxes; edge(t,c,c') = SCIP lower bound of the priced period-t cost with entry level in c and exit level in c'.
Every feasible plan follows one path of cells, so the shortest path is a valid lower bound; edges are evaluated lazily and the cells on the path are split where the two neighbouring periods disagree."""
import wnolag; from wnolag import *; import pickle,itertools
def esub(a):
    t,co,TL,bd=a; m,v=wnolag.D_.model(t); m.setObjective(ps.quicksum(c*v[j] for j,c in co.items()),'minimize')
    for j,(l,h) in bd.items(): m.chgVarLb(v[j],l); m.chgVarUb(v[j],h)
    m.setParam('limits/time',TL); m.setParam('limits/gap',2e-4); m.setParam('limits/absgap',5e-3); m.setParam('numerics/feastol',1e-7); m.optimize(); st=m.getStatus()
    if st=='infeasible': return np.inf,None,st
    x=None
    if m.getNSols(): S=m.getBestSol(); x={j:m.getSolVal(S,w) for j,w in v.items()}
    return m.getDualbound(),x,st
if __name__=='__main__':
    nm=sys.argv[1]; NW=int(sys.argv[2]); TT=float(sys.argv[3]); wnolag.D_=D=Dec(nm); y=np.load('runs/wnolag_%s.npz'%nm)['y']; T=D.T; lam,mu=y[:-1],y[-1]; bdL=[[(i,a,b) for i,(t,a,b) in enumerate(D.link) if t==k] for k in range(T-1)]; assert all(len(q)==3 for q in bdL)
    root=[tuple((max(D.P.lb[a],D.P.lb[b]),min(D.P.ub[a],D.P.ub[b])) for i,a,b in q) for q in bdL]; cells=[[((),)]]+[[r] for r in root]+[[((),)]]        # cells[k]: boxes at boundary k (0 = start, T = end)
    pool=mp.get_context('fork').Pool(NW,init,(nm,)); t0=time.time(); E={}; H=[]      # E[t][(c,c')]=(bound,x,evaluated)
    def bd(t,c,c2):
        r={}
        if t>0: r.update({b:c[n] for n,(i,a,b) in enumerate(bdL[t-1])})
        if t<T-1: r.update({a:c2[n] for n,(i,a,b) in enumerate(bdL[t])})
        return r
    LBE=[{} for _ in range(T)]; const=mu*D.need; fn='runs/wnodp_%s.pkl'%nm; ne=0
    def par(c,cs): return c
    def path(skip=None):
        V=[{c:(np.inf,None) for c in cs} for cs in cells]; V[0][cells[0][0]]=(0.,None)
        for t in range(T):
            for c2 in cells[t+1]:
                best=(np.inf,None)
                for c in cells[t]:
                    e=LBE[t].get((c,c2)); w=V[t][c][0]+(e[0] if e else -1e9)
                    if w<best[0]: best=(w,c)
                V[t+1][c2]=best
        c=cells[T][0]; p=[c]
        for t in range(T,0,-1): c=V[t][c][1]; p.append(c); 
        return V[T][cells[T][0]][0]+const,p[::-1]
    LBE=[{(c,c2):(-1e9,None,False) for c in cells[t] for c2 in cells[t+1]} for t in range(T)]; it=0; pr=0; UB=D.UB; bestLB=-np.inf; co=[D.coef(t,lam,mu) for t in range(T)]
    print(nm,'start',UB,flush=True)
    while time.time()-t0<TT:
        L,p=path(); todo=[(t,p[t],p[t+1]) for t in range(T) if not LBE[t][p[t],p[t+1]][2]]
        if todo:
            # fill idle workers with other cheap unevaluated edges next to the path
            res=pool.map(esub,[(t,co[t],90,bd(t,c,c2)) for t,c,c2 in todo],chunksize=1); ne+=len(todo)
            for (t,c,c2),(b,x,st) in zip(todo,res): LBE[t][c,c2]=(max(b,LBE[t][c,c2][0]),x,True)
            continue
        bestLB=max(bestLB,L); it+=1
        if time.time()-pr>25: pr=time.time(); print('  it',it,'bound %.4f'%bestLB,'UB %.4f'%UB,'gap %.2f%%'%(100*(UB-bestLB)/UB),'cells',[len(c) for c in cells[1:-1]],'edges solved',ne,'%.0fs'%(time.time()-t0),flush=True); pickle.dump((cells,LBE,bestLB),open(fn,'wb'))
        if bestLB>UB*(1-9e-5): print('CLOSED'); break
        # disagreement at each boundary, priced
        best=(-1,)
        for k in range(1,T):
            xa,xb=LBE[k-1][p[k-1],p[k]][1],LBE[k][p[k],p[k+1]][1]
            for n,(i,a,b) in enumerate(bdL[k-1]):
                l,h=p[k][n]; va,vb=xa[a],xb[b]; g=abs(va-vb)*(abs(lam[i])+3); 
                if h-l>1e-3 and g>best[0]: best=(g,k,n,min(max(.5*(va+vb),l+.1*(h-l)),h-.1*(h-l)))
        g,k,n,m_=best
        if g<1e-4: print('no disagreement left: path is consistent, value',L); break
        c=p[k]; c1=tuple((l,m_) if q==n else (l,h) for q,(l,h) in enumerate(c)); c2=tuple((m_,h) if q==n else (l,h) for q,(l,h) in enumerate(c)); cells[k].remove(c); cells[k]+=[c1,c2]
        for (a_,b_),e in list(LBE[k-1].items()):
            if b_==c:
                del LBE[k-1][a_,b_]; v=e[1][bdL[k-1][n][1]] if e[1] else None
                for d_,ins in ((c1,v is not None and v<=m_),(c2,v is not None and v>=m_)): LBE[k-1][a_,d_]=(e[0],e[1] if ins else None,bool(e[2] and (ins or e[0]==np.inf)))
        for (a_,b_),e in list(LBE[k].items()):
            if a_==c:
                del LBE[k][a_,b_]; v=e[1][bdL[k-1][n][2]] if e[1] else None
                for d_,ins in ((c1,v is not None and v<=m_),(c2,v is not None and v>=m_)): LBE[k][d_,b_]=(e[0],e[1] if ins else None,bool(e[2] and (ins or e[0]==np.inf)))
    pickle.dump((cells,LBE,bestLB),open(fn,'wb')); print('FINAL',nm,'bound',bestLB,'UB',UB,'edges',ne,'%.0fs'%(time.time()-t0))
