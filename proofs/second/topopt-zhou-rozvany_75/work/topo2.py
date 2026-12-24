"""sparse extraction for the 60x40 models: element matrices on free dofs, checkerboard rows"""
import sys; sys.path[:0]=['work','.']
from show import *; import numpy as np; from scipy import sparse
def ext(nm):
    P=read(nm); B=P.int; bi={j:i for i,j in enumerate(B)}; own={}; tv={j for j,c in P.g.items() if c}; el={}; eq=[]; chk=[]; vol=None
    for k in range(P.m):
        if P.con[k] and P.con[k][0]!='n':
            sq=[];cr=[]; st=[P.con[k]]
            while st:
                e=st.pop()
                if e[0]=='+': st+=e[1:]
                elif e[0]=='neg': assert e[1][0]=='*'; cr.append((e[1][1][1],e[1][2][1]))
                elif e[0]=='^': assert float(e[2][1])==2; sq.append(e[1][1])
                elif e[0]=='*': assert e[1]==e[2]; sq.append(e[1][1])
                else: raise ValueError(e)
            assert len(cr)==1 and len(set(sq))==len(sq); i,j=cr[0]; b,t=(i,j) if i in bi else (j,i); assert t in tv; el[bi[b]]=(t,sorted(sq))
        else:
            r={j:c for j,c in P.J[k].items() if c}
            if all(j in bi for j in r):
                if len(r)==len(B): vol=P.cu[k]
                else: chk.append(({bi[j]:c for j,c in r.items()},P.cu[k]))
            else: eq.append((r,P.cl[k])); assert P.cl[k]==P.cu[k]
    E=len(B); sown={j:e for e,(t,q) in el.items() for j in q}; loc={j:i for e,(t,q) in el.items() for i,j in enumerate(q)}
    ed=[{} for _ in range(E)]; f=np.zeros(len(eq))
    for r_,(r,c) in enumerate(eq):
        f[r_]=c
        for j,v in r.items(): ed[sown[j]].setdefault(r_,np.zeros(len(el[sown[j]][1])))[loc[j]]=v
    dof=[sorted(d) for d in ed]; A=[np.array([d[r] for r in sorted(d)]) for d in ed]; return P,el,dof,A,f,vol,chk
if __name__=='__main__':
    nm=sys.argv[1]; P,el,dof,A,f,vol,chk=ext(nm); E=len(el); n=len(f); print(nm,'elements',E,'eq',n,'dofs per el',sorted({len(d) for d in dof}),'vol',vol,'checker rows',len(chk),sorted({len(r) for r,_ in chk}),{u for _,u in chk},'loads',[(i,v) for i,v in enumerate(f) if v][:5],flush=True)
    Kl=[a@a.T for a in A]; X=[solx(P,d) for d in readsol(nm).values()]; X.sort(key=lambda x:objective(P,x)); b0=np.array([X[0][j] for j in P.int]); 
    I=np.concatenate([np.repeat(d,len(d)) for d in dof]); J=np.concatenate([np.tile(d,len(d)) for d in dof]); 
    from scipy.sparse.csgraph import reverse_cuthill_mckee; S=sparse.csr_matrix((np.ones(len(I)),(I,J)),shape=(n,n)); p=reverse_cuthill_mckee(S,symmetric_mode=True); ip=np.argsort(p); bw=max(max(ip[d])-min(ip[d]) for d in dof); print('bandwidth',bw,'isolated rows',int((np.asarray(S.sum(1)).ravel()==0).sum()),'best listed',objective(P,X[0]),violation(P,X[0]),'sum b',b0.sum(),flush=True)
    import pickle; pickle.dump(dict(dof=[ip[d] for d in dof],K=Kl,f=f[p],perm=p,bw=bw,vol=vol,chk=chk,b0=b0,E=E,n=n),open('work/%s.pkl'%nm,'wb'))
