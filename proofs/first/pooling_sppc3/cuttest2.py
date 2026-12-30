"""Own test of the cuts over all quality rows (not by the author of vcut.py): for every sampled cut the largest violation is SEARCHED
by alternating linear programs over true flows of one pool (w=q*y exact): y,V for fixed mix q, then q,V for fixed deliveries y.
All limits are read here from the network rows. V = everything else a source sends to a terminal of the cut (a larger set than the true one)."""
import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, scipy.sparse as sp, pickle, time, highspy
import vcut; from vcut import *
vcut.INST='c3'; m=full(model('c3')); N=Net_(m); I,L,T=m['I'],m['L'],m['T']; nw,nz=m['nw'],m['nz']; seed=int(sys.argv[1]); num=int(sys.argv[2]); rng=np.random.default_rng(seed)
zi,zt=N.zi,N.zt; src=np.r_[I,zi]; ter=np.r_[T,zt]; lp_=np.r_[L,-np.ones(nz,int)]; nS=src.max()+1; nT=ter.max()+1; nL=L.max()+1
A=m['A'][:m['mnet']].tocsr(); b=m['rhs'][:m['mnet']]; su=np.full(nS,np.inf); tu=np.full(nT,np.inf); pc=np.full(nL,np.inf); Q=[[] for _ in range(nT)]; odd=0
for r in range(A.shape[0]):
    j=A.indices[A.indptr[r]:A.indptr[r+1]]; v=A.data[A.indptr[r]:A.indptr[r+1]]
    if j.max()>=nw+nz: odd+=1; continue
    if b[r]==0: t=set(ter[j]); assert len(t)==1; t=t.pop(); g=np.zeros(nS); g[src[j]]=v; Q[t].append(g); continue
    assert np.all(v==1); s,t,l=set(src[j]),set(ter[j]),set(lp_[j])
    if len(s)==1 and set(np.where(src==src[j[0]])[0])==set(j): su[src[j[0]]]=b[r]
    elif len(t)==1 and set(np.where(ter==ter[j[0]])[0])==set(j): tu[ter[j[0]]]=b[r]
    elif len(l)==1 and set(np.where(lp_==lp_[j[0]])[0])==set(j): pc[lp_[j[0]]]=b[r]
    else: odd+=1
print('rows not understood',odd,'limits missing',np.isinf(su).sum(),np.isinf(tu).sum(),np.isinf(pc).sum(),'quality rows',sorted({len(q) for q in Q}),flush=True); Q=[np.array(q).reshape(-1,nS) for q in Q]
def lpmax(c,G,h,E=None,e=None,ub=None):
    n=len(c); H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',1); M=G if E is None else np.vstack([G,E]); M=sp.csc_matrix(M); lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=M.shape[0]; lp.col_cost_=-c; lp.col_lower_=np.zeros(n); lp.col_upper_=np.minimum(ub,1e30); lp.row_lower_=np.r_[np.full(len(h),-1e30),[] if e is None else e]; lp.row_upper_=np.r_[h,[] if e is None else e]
    lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=M.indptr; lp.a_matrix_.index_=M.indices; lp.a_matrix_.value_=M.data; H.passModel(lp); H.run()
    return np.array(H.getSolution().col_value) if H.getModelStatus()==highspy.HighsModelStatus.kOptimal else None
def attack(c,starts=6,its=8):
    l=c['l']; P=N.pool[l]; S=[P['T'][a] for a in c['act']]; row=prove(N,l,S,c['al'],c['be'],c['cells'],c['cond'])
    if row is None: return None
    col,val,d,need=row; full_=np.zeros(m['n']); np.add.at(full_,col,val); il=sorted(set(I[L==l].tolist())); TT=sorted(set(T[L==l].tolist())); ni,nt=len(il),len(TT); a=np.zeros((ni,nt))
    for p in np.where(L==l)[0]: a[il.index(I[p]),TT.index(T[p])]=full_[p]
    bq=np.array([full_[nw+nz+m['qi'][l,i]] for i in il]); arcs={}
    for p in np.where((lp_!=l)&np.isin(ter,S))[0]: k=(int(src[p]),int(ter[p])); arcs[k]=max(arcs.get(k,-1e99),full_[p])
    K=list(arcs); cv=np.array([arcs[k] for k in K]); nv=len(K); UB=np.array([min(m['UY'][l,t],pc[l]) for t in TT]); fq=[]; gy=[]
    for l_,kd,e,al,sg in need:
        if kd==0: fq.append(sg*(np.array([i==e for i in il],float)-al))
        else: gy.append(sg*(np.array([t==e for t in TT],float)-al))
    Vt=np.zeros((len(S),nv)); Vs=np.zeros((ni,nv)); Vq=[]
    for k,(j,t) in enumerate(K):
        Vt[S.index(t),k]=1
        if j in il: Vs[il.index(j),k]=1
    qrows=[np.array([[g[j] if t==s else 0. for j,t in K] for g in Q[s]]).reshape(-1,nv) for s in S]; best=-1e99; feas=0
    for st in range(starts):
        for tr in range(5):          # a random mix that keeps the splits
            q=lpmax(rng.normal(size=ni),np.vstack(fq) if fq else np.zeros((0,ni)),np.zeros(len(fq)),np.ones((1,ni)),np.ones(1),np.ones(ni))
            if q is None: return None
            q2=lpmax(rng.normal(size=ni),np.vstack(fq) if fq else np.zeros((0,ni)),np.zeros(len(fq)),np.ones((1,ni)),np.ones(1),np.ones(ni)); z=rng.random()*(st%2); q=(1-z)*q+z*q2; break
        old=-1e99
        for it in range(its):
            G=[np.r_[np.ones(nt),np.zeros(nv)][None]]; h=[np.array([pc[l]])]
            for k,s in enumerate(S):
                e=np.zeros(nt); e[TT.index(s)]=1; G.append(np.r_[e,Vt[k]][None]); h.append(np.array([tu[s]])); G.append(np.hstack([(Q[s][:,il]@q)[:,None]*e[None],qrows[k]])); h.append(np.zeros(len(Q[s])))
            G.append(np.hstack([q[:,None]*np.ones((1,nt)),Vs])); h.append(su[il])
            for g in gy: G.append(np.r_[g,np.zeros(nv)][None]); h.append(np.zeros(1))
            x=lpmax(np.r_[q@a,cv],np.vstack(G),np.concatenate(h),ub=np.r_[UB,np.full(nv,1e30)])
            if x is None: break
            y=x[:nt]; G=[]; h=[]
            for k,s in enumerate(S): ys=y[TT.index(s)]; G.append(np.r_[np.zeros(ni),Vt[k]][None]); h.append(np.array([tu[s]-ys])); G.append(np.hstack([Q[s][:,il]*ys,qrows[k]])); h.append(np.zeros(len(Q[s])))
            G.append(np.hstack([np.eye(ni)*y.sum(),Vs])); h.append(su[il])
            for f in fq: G.append(np.r_[f,np.zeros(nv)][None]); h.append(np.zeros(1))
            x2=lpmax(np.r_[a@y+bq,cv],np.vstack(G),np.concatenate(h),np.r_[np.ones(ni),np.zeros(nv)][None],np.ones(1),np.r_[np.ones(ni),np.full(nv,1e30)])
            if x2 is None: break
            q=np.maximum(x2[:ni],0); q/=q.sum(); v=q@a@y+bq@q+cv@x2[ni:]-d; feas+=1; best=max(best,v)
            if v<old+1e-6: break
            old=v
    sc=max(1.,abs(full_).max()); return best,sc,len(need),feas
R=pickle.load(open('root_c3.pkl','rb')); PK=Pack('cuts/cuts'); tot=int(PK.idx.max())+1; used=np.unique(PK.idx); t0=time.time()
for name,get,ids in (('root',lambda j:dict(R['cuts'][j],cond=[]),rng.choice(len(R['cuts']),min(num,len(R['cuts'])),replace=False)),('nodes',lambda j:PK.get((int(j),)),np.sort(rng.choice(used,num,replace=False)))):
    B=[];nn=0;bad=0
    for j in ids:
        z=attack(get(j))
        if z is None: bad+=1; continue
        B.append(z[:2]+z[2:]); 
    B=np.array(B); print(name,'cuts tested',len(B),'not usable',bad,'with splits',int((B[:,2]>0).sum()),'| largest violation %.2e'%B[:,0].max(),'relative %.1e'%(B[:,0]/B[:,1]).max(),'| reached within 0.5:',int((B[:,0]>-.5).sum()),'within 5:',int((B[:,0]>-5).sum()),'median distance %.2f'%np.median(-B[:,0]),'%.0fs'%(time.time()-t0),flush=True)
