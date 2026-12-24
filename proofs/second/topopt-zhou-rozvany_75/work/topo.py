"""zhou-rozvany: extract c(b)=min sum |sig_i|^2/b_i s.t. A sig=f"""
import sys; sys.path.insert(0,'.')
from show import *; import numpy as np
def load(nm='topopt-zhou-rozvany_75'):
    P=read(nm); n=len(P.int); B=P.int; bi={j:i for i,j in enumerate(B)}; tv=[j for j,c in P.g.items() if c]; assert all(P.g[j]==1 for j in tv); own={}; rows=[]
    def quad(e,s,acc):
        o=e[0]
        if o=='+': [quad(a,s,acc) for a in e[1:]]
        elif o=='neg': quad(e[1],-s,acc)
        elif o=='-': quad(e[1],s,acc); quad(e[2],-s,acc)
        elif o=='^': assert e[1][0]=='v' and float(e[2][1])==2; acc[(e[1][1],e[1][1])]=acc.get((e[1][1],e[1][1]),0)+s
        elif o=='*':
            if e[1][0]=='n': quad(e[2],s*float(e[1][1]),acc)
            elif e[1][0]=='v' and e[2][0]=='v': k=tuple(sorted((e[1][1],e[2][1]))); acc[k]=acc.get(k,0)+s
            else: raise ValueError(e)
        else: raise ValueError(e)
    el=[None]*n; vol=None; L=[]
    for k in range(P.m):
        r={j:c for j,c in P.J[k].items() if c}
        if P.con[k] and P.con[k][0]!='n':
            a={}; quad(P.con[k],1.,a); assert not r and P.cu[k]==0 and P.cl[k]==-math.inf
            sq=[i for (i,j),c in a.items() if i==j]; assert all(abs(a[i,i]-1)<1e-12 for i in sq); cr=[(t,c) for t,c in a.items() if t[0]!=t[1]]; assert len(cr)==1 and cr[0][1]==-1
            i,j=cr[0][0]; b=i if i in bi else j; t=j if b==i else i; assert t in tv; el[bi[b]]=(t,sq)
        elif all(j in bi for j in r): vol=(r,P.cu[k])
        else: assert P.cl[k]==P.cu[k]; L.append((r,P.cl[k]))
    sv=[j for t,q in el for j in q]; ps={j:i for i,j in enumerate(sv)}; A=np.zeros((len(L),len(sv))); f=np.zeros(len(L))
    for k,(r,c) in enumerate(L):
        for j,v in r.items(): A[k,ps[j]]=v
        f[k]=c
    off=np.cumsum([0]+[len(q) for t,q in el]); return P,el,A,f,vol,off,sv
if __name__=='__main__':
    P,el,A,f,vol,off,sv=load(); n=len(el); print('elements',n,'stress comps',set(np.diff(off)),'eq rows',A.shape,'rank',np.linalg.matrix_rank(A),'loads',[(k,v) for k,v in enumerate(f) if v],'vol',set(vol[0].values()),vol[1])
    Ks=np.array([A[:,off[i]:off[i+1]]@A[:,off[i]:off[i+1]].T for i in range(n)]); print('element stiffness norms',np.unique(np.linalg.norm(Ks,axis=(1,2)).round(6))[:5])
    import clarabel; from scipy import sparse
    # root relaxation: min sum t, |sig|^2<=t b ; rotated cone via (t+b, t-b, 2 sig)
    ns=A.shape[1]; nv=2*n+ns; q=np.r_[np.ones(n),np.zeros(n+ns)]; G=[];h=[];cones=[]
    G.append(sparse.hstack([sparse.csr_matrix((A.shape[0],2*n)),sparse.csr_matrix(A)])); h.append(f); cones.append(clarabel.ZeroConeT(len(f)))
    I=sparse.identity(n); Z=sparse.csr_matrix((n,n)); Zs=sparse.csr_matrix((n,ns)); G+= [sparse.hstack([Z,I,Zs]),sparse.hstack([Z,-I,Zs]),sparse.csr_matrix(np.r_[np.zeros(n),np.ones(n),np.zeros(ns)][None])]; h+=[np.ones(n),np.zeros(n),np.array([vol[1]])]; cones.append(clarabel.NonnegativeConeT(2*n+1))
    for i in range(n):
        k=off[i+1]-off[i]; M=sparse.lil_matrix((k+2,nv)); M[0,i]=-1; M[0,n+i]=-1; M[1,i]=-1; M[1,n+i]=1
        for a in range(k): M[2+a,2*n+off[i]+a]=-2
        G.append(M); h.append(np.zeros(k+2)); cones.append(clarabel.SecondOrderConeT(k+2))
    s_=clarabel.DefaultSettings(); s_.verbose=False; r=clarabel.DefaultSolver(sparse.csc_matrix((nv,nv)),q,sparse.vstack(G).tocsc(),np.concatenate(h),cones,s_).solve(); x=np.array(r.x); b=x[n:2*n]; print('root',r.status,r.obj_val,r.solve_time,'fractional',((b>1e-4)&(b<1-1e-4)).sum(),np.sort(b)[:40].round(3))
    X=[solx(P,d) for d in readsol(P.name).values()]; X.sort(key=lambda x:objective(P,x)); bb=[int(round(X[0][j])) for j in P.int]; print('best design',objective(P,X[0]),violation(P,X[0]),sum(bb)); np.savez('work/zr.npz',A=A,f=f,off=off,Ks=Ks,b0=np.array(bb),root=b)
    K=np.tensordot(np.array(bb,float),Ks,1); u=np.linalg.lstsq(K,f,rcond=None)[0]; print('compliance of design',f@u,'residual',abs(K@u-f).max())
