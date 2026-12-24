import inf1; from inf1 import *; import highspy, scipy.sparse as sp
f=cv(P.obj)+sum(float(c)*val[j] for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c); H,gr=ca.hessian(f,p); F=ca.Function('F',[p],[f,gr,H])
lb=np.array(P.lb[:64],float); ub=np.array(P.ub[:64],float); rows=[]; skipped=[]
for k in range(P.m):
    if k in used: continue
    js=[(j,float(c)) for j,c in P.J[k].items() if c]
    if NLV[k] or any(j>=64 for j,_ in js): 
        skipped.append(k); continue
    rows.append((js,P.cl[k] if P.cl[k]>-1e19 else -1e30,P.cu[k] if P.cu[k]<1e19 else 1e30))
def rng_lp(lb,ub,extra=()):
    h=highspy.Highs(); h.setOptionValue('output_flag',False); [h.addVar(a,b) for a,b in zip(lb,ub)]
    for js,a,b in list(rows)+list(extra): h.addRow(a,b,len(js),np.array([j for j,_ in js],dtype=np.int32),np.array([c for _,c in js]))
    L=lb.copy(); U=ub.copy()
    for j in range(64):
        for sg in (1.,-1.):
            h.changeColCost(j,sg); h.run(); assert h.getModelStatus()==highspy.HighsModelStatus.kOptimal,h.getModelStatus(); v=h.getInfo().objective_function_value*sg
            if sg>0: L[j]=max(L[j],v-1e-9)
            else: U[j]=min(U[j],v+1e-9)
        h.changeColCost(j,0.)
    return L,U
L,U=rng_lp(lb,ub)
# independent prices: union of prices tied by two-variable equalities
eqs=[(js,a) for js,a,b in rows if a==b]; assert all(len(js)==2 and a==0 for js,a in eqs); g_=nx.Graph(); g_.add_nodes_from(range(64)); [g_.add_edge(js[0][0],js[1][0],js=dict(js)) for js,a in eqs]; Nb=np.zeros((64,0)); reps=[]
for comp in nx.connected_components(g_):
    r=min(comp); w={r:1.}
    for u,v in nx.bfs_edges(g_,r): js=g_[u][v]['js']; w[v]=-w[u]*js[u]/js[v]
    c=np.zeros((64,1)); 
    for j,a in w.items(): c[j,0]=a
    Nb=np.c_[Nb,c]; reps.append(r)
if __name__=='__main__':
    print('rows left out (not purely in prices)',len(skipped),'price range after linear rows: relative width median %.3f max %.3f'%(np.median((U-L)/X[:64]),((U-L)/X[:64]).max()),'independent prices',Nb.shape[1])
    rng=np.random.default_rng(1); lo=None
    for q in range(1500):
        z=rng.random(len(reps)) if q%2 else rng.integers(0,2,len(reps)).astype(float); x=Nb@(L[reps]+(U[reps]-L[reps])*z); hh=Nb.T@np.array(F(x)[2])@Nb; lo=hh.copy() if lo is None else np.minimum(lo,hh); hi=hh.copy() if q==0 else np.maximum(hi,hh)
    C=(lo+hi)/2; R=(hi-lo)/2; w,V=np.linalg.eigh(-C); S=V/np.sqrt(w); print('centre eigenvalues',w[[0,-1]],'sampled-radius test (needs <1): %.3f'%np.linalg.norm(np.abs(S).T@R@np.abs(S),2)); d=1/np.sqrt(np.diag(-C)); M=d[:,None]*(-C)*d; Q=d[:,None]*R*d; print('scaled: smallest eigenvalue of centre %.3f, norm of radius %.3f'%(np.linalg.eigvalsh(M)[0],np.linalg.norm(Q,2)),'diagonal radius',np.round(np.diag(Q),2)[:12])
