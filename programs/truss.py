"""25-bar truss with discrete sizes: N_i = c_i*A_i*e_i(u), |N_i|<=40 A_i, |u|<=.35 on four dofs, equilibrium.
   Branch and bound over size-index intervals; LP with McCormick envelopes; strain ranges tightened at the root."""
import sys,time,heapq,itertools; from nl import *; from ledger import rec; import numpy as np, highspy
nm=sys.argv[1]; TL=float(sys.argv[2]); P=read(nm); nz=lambda r:{j:c for j,c in r.items() if c}
X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x))); U=list(range(25,43)); M=25
w=np.zeros(P.n)
for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)): w[j]=c
W=w[43:68]; assert abs(w.sum()-W.sum())<1e-12
B=np.zeros((M,18)); rng=np.random.default_rng(0)
def ev(e,x):
    from nl import activity
    return e
for i in range(M):
    b0=np.zeros(P.n); b0[i]=1.
    for d in range(18):
        x=b0.copy(); x[25+d]=1.; B[i,d]=activity(P,i,x)              # row i: x_i*expr - x_{118+i} = 0
    assert nz(P.J[i])=={118+i:-1.} and P.cl[i]==P.cu[i]==0
for _ in range(20): x=rng.normal(size=P.n); assert max(abs(activity(P,i,x)-(x[i]*(B[i]@x[25:43])-x[118+i])) for i in range(M))<1e-9
c=np.zeros(M)
for i in range(M): r=nz(P.J[25+i]); assert r[i]==1 and P.cl[25+i]==P.cu[25+i]==0; c[i]=-r[43+i]; assert nz(P.J[50+i])=={43+i:-40.,68+2*i:1.} and nz(P.J[75+i])=={43+i:-40.,69+2*i:1.} and nz(P.J[118+2*i])=={68+2*i:-1.,118+i:1.} and nz(P.J[119+2*i])=={69+2*i:-1.,118+i:-1.}
Eq=np.zeros((18,M)); F=np.zeros(18)
for k in range(100,118):
    for j,v in nz(P.J[k]).items(): Eq[k-100,j-118]=v
    assert P.cl[k]==P.cu[k]; F[k-100]=P.cl[k]
grp={}; mem=[]
for i in range(M):
    r=nz(P.J[168+i]); assert r.pop(43+i)==-1; bs=tuple(sorted(r)); S=np.array([r[j] for j in bs]); mem.append(bs)
gl=sorted(set(mem)); G=len(gl); g=np.array([gl.index(b) for b in mem]); K=len(S); assert all(abs(np.array(sorted(nz(P.J[168+i]).values())[1:])-S).max()<1e-12 for i in range(M))
links=[k for k in range(168+M,P.m) if len(nz(P.J[k]))==2]
for k in range(168+M,P.m): assert (set(nz(P.J[k])) in [set(b) for b in gl] and P.cl[k]==P.cu[k]==1) or (k in links and P.cl[k]==P.cu[k]==0 and sorted(nz(P.J[k]).values())==[-1.,1.] and all(43<=j<68 for j in nz(P.J[k])))
print(nm,'groups',G,'sizes',K,'listed',objective(P,X),'viol',violation(P,X)); ul=np.array([P.lb[j] for j in U]); uu=np.array([P.ub[j] for j in U])
def fem(A):                       # equilibrium Eq N = F, N = c A B u
    Km=Eq@((c*A)[:,None]*B); u=np.linalg.solve(Km,F); return u,c*A*(B@u)
def ok(A,tol=1e-9):
    u,N=fem(A); return (u>=ul-tol).all() and (u<=uu+tol).all() and (abs(N)<=40*A+tol).all()
def full(idx):
    A=S[idx][g]; u,N=fem(A); x=np.zeros(P.n); x[:M]=c*A; x[25:43]=u; x[43:68]=A; x[68:118]=40*np.repeat(A,2); x[118:143]=N
    for q,b in enumerate(gl): x[b[idx[q]]]=1
    return x
Wg=np.array([W[g==q].sum() for q in range(G)]); id0=np.array([int(np.argmax([X[j] for j in b])) for b in gl]); print('listed sizes',S[id0],'weight',Wg@S[id0],'feasible',ok(S[id0][g]))
def search(sec):                  # randomised local search with 1-, 2- and 3-moves
    t0=time.time(); best=id0.copy(); bv=Wg@S[best]; cur=best.copy(); cv=bv
    while time.time()-t0<sec:
        T=.02*bv*max(0,1-(time.time()-t0)%20/18)**2*rng.random(); k=rng.integers(1,4 if G<20 else 5); q=rng.choice(G,k,replace=False); n=cur.copy(); n[q]=np.clip(n[q]+rng.integers(-3,4,k),0,K-1); v=Wg@S[n]
        if v<cv+T and v!=cv and ok(S[n][g]):
            cur,cv=n,v
            if v<bv-1e-9: best,bv=n.copy(),v
        if rng.random()<2e-5: cur,cv=best.copy(),bv
    return best,bv
best,bv=search(float(sys.argv[3])); x=full(best); print('best found',bv,'model objective',objective(P,x),'viol',violation(P,x),'sizes',S[best],flush=True)
# --- LP: u(18) N(25) A(G) ; e=Bu
def lp(lo,hi,el,eu,obj=None,cut=None):
    H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); inf=highspy.kHighsInf
    Al,Au=S[lo][g],S[hi][g]; n=18+M+G; R=[];L=[];Q=[]
    a=np.zeros((18,n)); a[:,18:18+M]=Eq; R.append(a); L+=list(F); Q+=list(F)
    a=np.zeros((M,n)); a[:,:18]=B; R.append(a); L+=list(el); Q+=list(eu)
    I=np.arange(M)
    for (A0,e0,s) in ((Al,el,1),(Au,eu,1),(Au,el,-1),(Al,eu,-1)):   # (A-A0)(e-e0) >=0 / <=0
        a=np.zeros((M,n)); a[:,:18]=-(c*A0)[:,None]*B; a[I,18+I]=1.; a[I,18+M+g]=-c*e0; r=-c*A0*e0
        R.append(a); L+=list(r) if s>0 else [-inf]*M; Q+=[inf]*M if s>0 else list(r)
    for s in (1,-1): a=np.zeros((M,n)); a[I,18+I]=s; a[I,18+M+g]=-40.; R.append(a); L+=[-inf]*M; Q+=[0.]*M
    if cut is not None: a=np.zeros((1,n)); a[0,18+M:]=Wg; R.append(a); L.append(-inf); Q.append(cut)
    R=np.vstack(R); m=highspy.HighsLp(); m.num_col_=n; m.num_row_=len(R); m.col_cost_=np.r_[np.zeros(18+M),Wg] if obj is None else obj
    m.col_lower_=np.r_[np.where(np.isfinite(ul),ul,-inf),-40*Au,S[lo]]; m.col_upper_=np.r_[np.where(np.isfinite(uu),uu,inf),40*Au,S[hi]]; m.row_lower_=np.array(L); m.row_upper_=np.array(Q)
    import scipy.sparse as sp; Rs=sp.csr_matrix(R); m.a_matrix_.format_=highspy.MatrixFormat.kRowwise; m.a_matrix_.start_=Rs.indptr; m.a_matrix_.index_=Rs.indices; m.a_matrix_.value_=Rs.data; H.passModel(m); H.run(); ms=H.getModelStatus()
    if ms==highspy.HighsModelStatus.kInfeasible: return None
    assert ms==highspy.HighsModelStatus.kOptimal,ms; return H
val=lambda H:H.getInfo().objective_function_value
def obbt(lo,hi,el,eu,cut,rounds):
    el,eu=el.copy(),eu.copy(); lo,hi=lo.copy(),hi.copy()
    for it in range(rounds):
        w0=(eu-el).sum(); n0=(hi-lo).sum()
        for i in range(M):
            for s in (1,-1):
                H=lp(lo,hi,el,eu,np.r_[s*B[i],np.zeros(M+G)],cut)
                if H is None: return None
                v=val(H)-1e-7*(1+abs(val(H)))
                if s>0: el[i]=max(el[i],v)
                else: eu[i]=min(eu[i],-v)
        for q in range(G):
            for s in (1,-1):
                o=np.zeros(18+M+G); o[18+M+q]=s; H=lp(lo,hi,el,eu,o,cut)
                if H is None: return None
                v=s*val(H)
                if s>0: lo[q]=max(lo[q],np.searchsorted(S,v-1e-6))
                else: hi[q]=min(hi[q],np.searchsorted(S,v+1e-6,side='right')-1)
        if (lo>hi).any(): return None
        if (eu-el).sum()>.97*w0 and (hi-lo).sum()==n0: break
    return lo,hi,el,eu
if __name__=='__main__':
    t0=time.time(); em=40/c; lo=np.zeros(G,int); hi=np.full(G,K-1); inc=bv; cut=inc-1e-6; el,eu=-em,em.copy()
    H=lp(lo,hi,el,eu); print('root LP',val(H)); lo,hi,el,eu=obbt(lo,hi,el,eu,cut,12); H=lp(lo,hi,el,eu); print('after tightening',val(H),'size ranges',list(zip(S[lo],S[hi])),'relative strain width',((eu-el)/(2*em)).round(3),round(time.time()-t0),'s',flush=True)
    heap=[(val(H),0,lo,hi,el,eu,np.array(H.getSolution().col_value))]; cnt=0; rp=0; low=np.inf
    while heap and time.time()-t0<TL:
        v,_,lo,hi,el,eu,y=heapq.heappop(heap)
        if v>=cut: low=min(low,v); break
        if time.time()-rp>30: rp=time.time(); print('  bound %.4f inc %.4f open %d nodes %d %.0fs'%(v,inc,len(heap)+1,cnt,time.time()-t0),flush=True)
        A=y[18+M:]; e=B@y[:18]; N=y[18:18+M]; err=np.zeros(G); np.add.at(err,g,abs(N-c*A[g]*e)); err*=(hi>lo); q=int(np.argmax(err)) if err.max()>1e-9 else int(np.argmax(hi-lo)); k=int(np.clip(np.searchsorted(S,A[q]+1e-9,side='right')-1,lo[q],hi[q]-1)) if hi[q]>lo[q] else None
        if k is None:
            idx=lo.copy()
            if ok(S[idx][g]): inc=min(inc,Wg@S[idx]); best=idx; cut=inc-1e-6; print('leaf feasible',inc)
            continue
        for (l2,h2) in ((lo[q],k),(k+1,hi[q])):
            lo2,hi2=lo.copy(),hi.copy(); lo2[q],hi2[q]=l2,h2; r=(lo2,hi2,el,eu)
            if sys.argv[4:] and cnt<int(sys.argv[4]): r=obbt(lo2,hi2,el,eu,cut,2)
            cnt+=1
            if r is None: continue
            H=lp(*r)
            if H is None: continue
            vv=max(v,val(H)); y2=np.array(H.getSolution().col_value); up=np.array([np.searchsorted(S,a-1e-9) for a in y2[18+M:]]).clip(r[0],r[1])
            if Wg@S[up]<inc-1e-6 and ok(S[up][g]): inc=Wg@S[up]; best=up; cut=inc-1e-6; print('   *** rounding gives',inc,S[up],flush=True)
            if vv<cut: heapq.heappush(heap,(vv,cnt,*r,y2))
    lb=min([low,inc]+[h[0] for h in heap]); x=full(best); print('bound',lb,'best',inc,'nodes',cnt,'open',len(heap),round(time.time()-t0),'s viol',violation(P,x))
    r=rec(nm,float(min(lb,objective(P,x))),'numeric','branch and bound over section-size intervals, McCormick LP (HiGHS), strain ranges tightened, %d nodes'%cnt,x=list(x)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
