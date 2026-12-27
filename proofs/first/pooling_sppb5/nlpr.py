"""true rank-one solutions of the RELAXED network (17 pools of 186 units, all arcs) near the stuck nodes: smallest loss by successive LPs.   nlpr.py k n [cap]"""
from prove8 import *
from scipy.optimize import linprog
init(5.,17,0); p=G['p']; g=p.g; M=sp.csc_matrix(g.M); nS,nT=p.a.nS,p.a.nT; Pf=np.array([g.P[k] for k in range(g.nf)]); caps_=np.full(17,186.); mM=M.shape[0]; from scipy.optimize import linprog; PC=np.maximum(2*np.maximum(-linprog(g.c,A_ub=g.M,b_ub=g.u,bounds=(0,None),method='highs-ds').ineqlin.marginals,0),0)+60.; SL=-sp.identity(mM,format='csr')          # elastic rows, penalised
Mf=M[:,:g.nf]; Mz=M[:,g.nf:]; cf=g.c[:g.nf]; cz=g.c[g.nf:]; nz=g.n-g.nf; kf=p.kf
def ystep(X):          # X[l,i] mix
    L=len(X); blk=[]; c=[]
    for l in range(L): E=sp.csr_matrix((X[l,Pf[:,0]],(np.arange(g.nf),Pf[:,1])),shape=(g.nf,nT)); blk.append(Mf@E); c.append(cf@E)
    A=sp.vstack([sp.hstack(blk+[Mz,SL]),sp.hstack([sp.kron(sp.identity(L),np.ones((1,nT))),sp.csr_matrix((L,nz+mM))])]).tocsc(); r=linprog(np.r_[np.concatenate(c),cz,PC],A_ub=A,b_ub=np.r_[g.u,caps_[:L]],bounds=(0,None),method='highs'); return r.fun-LB,r.x[:L*nT].reshape(L,nT)
def slp(X,Y,dl):       # linearised in x and y, |dx|<=dl
    L=len(X); bx=[]; by=[]; cx=[]; cy=[]; f0=np.zeros(g.nf)
    for l in range(L):
        E=sp.csr_matrix((X[l,Pf[:,0]],(np.arange(g.nf),Pf[:,1])),shape=(g.nf,nT)); by.append(Mf@E); cy.append(cf@E); E=sp.csr_matrix((Y[l,Pf[:,1]],(np.arange(g.nf),Pf[:,0])),shape=(g.nf,nS)); bx.append(Mf@E); cx.append(cf@E)          # f = x0*y + dx*y0
    A=sp.vstack([sp.hstack(by+bx+[Mz,SL]),sp.hstack([sp.kron(sp.identity(L),np.ones((1,nT))),sp.csr_matrix((L,L*nS+nz+mM))])]).tocsc(); Ae=sp.hstack([sp.csr_matrix((L,L*nT)),sp.kron(sp.identity(L),np.ones((1,nS))),sp.csr_matrix((L,nz+mM))]).tocsc()
    lo=np.r_[np.zeros(L*nT),np.maximum(-dl,-X.ravel()),np.zeros(nz+mM)]; hi=np.r_[np.full(L*nT,np.inf),np.minimum(dl,1-X.ravel()),np.full(nz+mM,np.inf)]
    r=linprog(np.r_[np.concatenate(cy),np.concatenate(cx),cz,PC],A_ub=A,b_ub=np.r_[g.u,caps_[:L]],A_eq=Ae,b_eq=np.zeros(L),bounds=np.c_[lo,hi],method='highs'); return X+r.x[L*nT:L*nT+L*nS].reshape(L,nS),r.fun-LB
def descend(X,it=60,dl=.2,tl=120.):
    v,Y=ystep(X); t0=time.time()
    for k in range(it):
        X1,pv=slp(X,Y,dl); X1=np.maximum(X1,0); X1/=X1.sum(1,keepdims=True); v1,Y1=ystep(X1)
        if v1<v-1e-6: X,Y,v=X1,Y1,v1; dl=min(dl*1.5,.5)
        else: dl/=3
        if dl<1e-4 or time.time()-t0>tl: break
    return v,X,Y
if __name__=='__main__':
    f=sys.argv[1]; R=[json.loads(l) for l in open(f+'/nodes.jsonl')]; k,n=int(sys.argv[2]),int(sys.argv[3]); S=[r for r in R if r['status']=='branched' and len(r['node'])>2 and len(r['node'][2])>=int(sys.argv[4]) and 17-1e-6<=r['v']<17.01]; S.sort(key=lambda r:-len(r['node'][2])); print(len(S),'nodes',flush=True); best=1e9
    for r in S[k::n]:
        nd=dec(r['node']); v,act,inf=solve(p,nd,G['pool'],tl=20.,pert=(0.,0.)); X=np.zeros((17,nS)); Yw=np.zeros((17,nT))
        for w,c,x,y in act: X[min(c,16)]+=w*x*y.sum()*(c<17); Yw[min(c,16)]+=w*y*(c<17)
        if (X.sum(1)<=0).any(): print(r['id'],'class without column'); continue
        X/=X.sum(1,keepdims=True); v0,_=ystep(X); vt,X,Y=descend(X,tl=60.)
        if vt<best: best=vt; np.savez('nlpr_%d.npz'%k,X=X,Y=Y,v=vt)
        print(r['id'],'limits',len(nd.fl),'count %.4f'%v,'loss of the mean mixes %.3f'%v0,'after descent %.4f'%vt,'best %.4f'%best,flush=True)
