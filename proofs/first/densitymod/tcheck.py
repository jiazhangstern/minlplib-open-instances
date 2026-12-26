# compare the LP values of tree.cpp with HiGHS on (1) the a,b,c form, (2) the original three kinds (only cases without fixed positions)
import numpy as np; from scipy.optimize import linprog
d=np.load('dm2.npz'); B,t=d['B'],d['t']; w=float(d['w']); K=384; wt=[.75,.125,.125]; cn=[61,8,7]; e1=[];e2=[]
for l in list(open('test.txt'))[:80]:
    a=l.split(); v=float(a[0]); sg=np.array(a[1:106],int); st=np.array(a[106:],int).reshape(3,K)
    lo=np.where(sg>0,t,-t); hi=np.where(sg<0,-t,t); lo=np.where(sg<0,-t,lo)
    def go(W,ub_cnt,bnd,extra):
        q=len(W); n=q*K; A=[];b=[]
        X=np.hstack([z*B for z in W]); I=np.eye(105)
        A.append(np.hstack([X,I,-I])); b.append(hi); A.append(-np.hstack([X,I,-I])); b.append(-lo)
        C=np.zeros((q,n+210)); [C.__setitem__((k,slice(k*K,(k+1)*K)),1) for k in range(q)]; A.append(C); b.append(np.array(ub_cnt,float))
        if extra: G=np.zeros((K,n+210)); [G.__setitem__((slice(None),slice(k*K,(k+1)*K)),np.eye(K)) for k in range(q)]; A.append(G); b.append(np.ones(K))
        r=linprog(np.r_[np.zeros(n),np.full(210,w)],A_ub=np.vstack(A),b_ub=np.concatenate(b),bounds=bnd+[(0,None)]*210,method='highs'); assert r.status==0; return r.fun
    bnd=[((1,1) if s>0 else (0,0) if s<0 else (0,1)) for s in st.ravel()]; e1.append(abs(go(wt,cn,bnd,0)-v))
    if not st.any(): e2.append(abs(go([.75,.875,1.],[53,1,7],[(0,1)]*(3*K),1)-v))
print('a,b,c form: cases',len(e1),'largest difference',max(e1)); print('three kinds: cases',len(e2),'largest difference',max(e2) if e2 else None)
