"""25-bar truss: with F_y the y-loads on nodes 1,2, mirror symmetry of the grouped structure gives F_y.K(A)^-1.(F-F_y)=0 for every A,
   so 10(u_y1+u_y2)=F_y.K(A)^-1.F_y <= 7 is a convex constraint in A.  Outer approximation MILP over discrete sizes."""
import sys; sys.argv=[sys.argv[0],sys.argv[1],'1','0.01']; exec(open('truss.py').read().split("# --- LP:")[0]); import networkx as nx
if links:                                      # space25: 25 separate choices tied by equalities A_i=A_j
    Gr=nx.Graph(); Gr.add_nodes_from(range(M)); [Gr.add_edge(*[j-43 for j in nz(P.J[k])]) for k in links]; comp=[sorted(a) for a in nx.connected_components(Gr)]; print('link groups',comp)
    g2=np.zeros(M,int)
    for q,a in enumerate(comp): g2[a]=q
else: g2=g; comp=[list(np.where(g==q)[0]) for q in range(G)]
G2=len(comp); Kg=[Eq[:,a]@(c[a][:,None]*B[a]) for a in comp]; s0=np.sign((Kg[0]+sum(Kg)).trace()); assert all(abs(k-k.T).max()<1e-9*abs(k).max() for k in Kg)
print('F',F)
# mirror y -> -y : permutation of nodes with sign flip of y dofs; nodes 0,1 fixed; find it by matching all group stiffness matrices
best_=None; nodes=6
for p in itertools.permutations(range(2,6)):
    pr=[0,1]+list(p); R=np.zeros((18,18))
    for a in range(6):
        for d in range(3): R[3*pr[a]+d,3*a+d]=-1. if d==1 else 1.
    if all(abs(R@k@R.T-k).max()<1e-9*abs(k).max() for k in Kg): best_=R; print('mirror found',pr); break
R=best_; Fy=np.zeros(18); Fy[[1,4]]=F[[1,4]]; Fs=(F+R@F)/2; Fa=(F-R@F)/2; dl=Fa-Fy; assert abs(R@Fy+Fy).max()<1e-12; print('antisymmetric load beyond F_y:',dl[abs(dl)>0])
sg=s0; W2=np.array([W[a].sum() for a in comp])
Fc=Fy+dl/2
def comp_(A,L=None): L=Fc if L is None else L; Km=sg*sum(a*k for a,k in zip(A,Kg)); u=np.linalg.solve(Km,L); return L@u,np.array([sg*u@k@u for k in Kg])
extra=comp_(np.full(G2,S[0]),dl/2)[0]; rhs=(abs(F[1])+abs(F[4]))*.35+extra*(1+1e-9); print('allowance for the non-convex remainder',extra)
for _ in range(200):
    A=rng.uniform(.1,3.4,G2); u,N=fem(A[g2]); C,gr=comp_(A); Cd,_=comp_(A,dl/2); assert abs(sg*(Fy@u)-(C-Cd))<1e-8*C and Cd<=extra; assert abs(gr@A-C)<1e-8*C
    A1=rng.uniform(.1,3.4,G2); C1,_=comp_(A1); assert C1>=2*C-gr@A1-1e-9*C
print('symmetry identity and cuts checked; F_y u limit',rhs)
A0=np.array([X[43+a[0]] for a in comp]); print('listed areas',A0,'compliance',comp_(A0)[0],'<=',rhs,'weight',W2@A0)
H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('mip_rel_gap',0.); H.setOptionValue('mip_abs_gap',1e-7); H.setOptionValue('threads',2); inf=highspy.kHighsInf; n=G2*K
for q in range(G2):
    for k in range(K): H.addVar(0,1); H.changeColCost(q*K+k,W2[q]*S[k]); H.changeColIntegrality(q*K+k,highspy.HighsVarType.kInteger)
    H.addRow(1,1,K,np.arange(q*K,q*K+K,dtype=np.int32),np.ones(K))
def cut(A): C,gr=comp_(A); H.addRow(C*C/rhs*(1-1e-10),inf,n,np.arange(n,dtype=np.int32),(gr[:,None]*S).ravel())   # tangent at the scaled point A*C/rhs
for _ in range(60): cut(rng.uniform(.1,3.4,G2))
cut(A0); it=0; nogood=0
while True:
    H.run(); v=H.getInfo().mip_dual_bound; z=np.array(H.getSolution().col_value).reshape(G2,K); idx=z.argmax(1); A=S[idx]; C,_=comp_(A); feas=ok(A[g2],1e-9)
    if it%10==0 or feas: print('it',it,'bound',round(v,6),'areas',A,'compliance',round(C,6),'fully feasible',feas,flush=True)
    if feas or v>W2@A0-1e-7: break
    if C>rhs: cut(A)
    else:
        u_,N_=fem(A[g2]); print('   excluded',A,round(W2@A,4),'worst |u|/.35',round(max(abs(u_[[0,1,3,4]]))/.35,6),'worst stress ratio',round((abs(N_)/(40*A[g2])).max(),4)) if nogood<400 else None
        H.addRow(-inf,G2-1,G2,np.array([q*K+idx[q] for q in range(G2)],dtype=np.int32),np.ones(G2)); nogood+=1
    it+=1
print('optimal value',v,'listed',objective(P,X),'no-good cuts',nogood)
lbv=min(v,W2@A0); r=rec(nm,float(lbv),'numeric','mirror symmetry turns the binding displacement limit into a convex compliance constraint (plus a constant allowance for a tiny asymmetric load); discrete outer approximation by HiGHS (%d rounds)'%it,x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
