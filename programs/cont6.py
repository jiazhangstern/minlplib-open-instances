"""cont6-qq: -Lap y + h^2(...)= 0 on a grid; recover the discrete PDE and the comparison bounds y(u=1.6) <= y <= y(u=1.4)."""
from show import *; import scipy.sparse as sp,scipy.sparse.linalg as sla,time
P=read('cont6-qq'); t0=time.time(); nm=[int(v[1:]) for v in P.vn[:P.n]]; U=[j for j in range(P.n) if P.lb[j]==1.4]; Y=[j for j in range(P.n) if P.lb[j]!=1.4]; ui={j:i for i,j in enumerate(U)}; yi={j:i for i,j in enumerate(Y)}; print('controls',len(U),'states',len(Y))
A=[[],[],[]]; q=np.zeros(P.m); own=np.full(P.m,-1); r=np.zeros(P.m); uo=np.full(P.m,-1); st=set()
for k in range(P.m):
    for t,c in full_poly(P,k).items():
        c=float(c)
        if len(t)==1: assert t[0] in yi; A[0].append(k);A[1].append(yi[t[0]]);A[2].append(c)
        elif t[0]==t[1]: q[k]=c; own[k]=yi[t[0]]
        else: a=[v for v in t if v in ui]; b=[v for v in t if v in yi]; r[k]=c; uo[k]=ui[a[0]]; assert len(a)==len(b)==1; own[k]=yi[b[0]] if own[k]<0 else own[k]; assert own[k]==yi[b[0]]
    assert P.cl[k]==P.cu[k]==0
A=sp.csr_matrix((A[2],(A[0],A[1])),shape=(P.m,len(Y))); print('rows',P.m,'square',A.shape,'y2 coef',set(np.round(q,12)),'uy coef',set(np.round(r,12)),'controls used',len(set(uo[uo>=0])),'%.0fs'%(time.time()-t0))
X=np.array(min([solx(P,z) for z in readsol('cont6-qq').values()],key=lambda x:objective(P,x))); y0=X[Y]; u0=X[U]
def solve(u,y):
    D=own>=0; O=sp.csr_matrix((np.ones(D.sum()),(np.where(D)[0],own[D])),shape=A.shape); uu=np.where(uo>=0,u[np.maximum(uo,0)],0.)
    for it in range(60):
        yo=np.where(D,y[np.maximum(own,0)],0.); F=A@y+q*yo**2+r*uu*yo; J=A+sp.diags(2*q*yo+r*uu)@O; d=sla.spsolve(J.tocsc(),-F); y=y+d
        if abs(d).max()<1e-11: break
    return y,abs(A@y+q*np.where(D,y[np.maximum(own,0)],0.)**2+r*uu*np.where(D,y[np.maximum(own,0)],0.)).max(),it
if __name__=='__main__':
    print('listed: y range',y0.min(),y0.max(),'u range',u0.min(),u0.max(),'share at bounds',np.mean((u0<1.4+1e-6)),np.mean((u0>1.6-1e-6)))
    lo,e1,i1=solve(np.full(len(U),1.6),y0+.1); hi,e2,i2=solve(np.full(len(U),1.4),y0+.5); print('u=1.6: y',lo.min(),lo.max(),'res %.1e it %d'%(e1,i1),'| u=1.4: y',hi.min(),hi.max(),'res %.1e it %d'%(e2,i2)); print('listed inside?',(y0>=lo-1e-7).all(),(y0<=hi+1e-7).all(),'mean width',(hi-lo).mean(),'max',(hi-lo).max(),'%.0fs'%(time.time()-t0)); np.savez('runs/cont6_rng.npz',lo=lo,hi=hi,Y=Y,U=U)
