import numpy as np, scipy.sparse as sp, clarabel, sys, time
def solve(m,ends=True):
    """angles at midpoints of m cells of [0,pi/2]; max h*sum rho_i ; rho_i+rho_j - w_ij cos <=1/4, w_ij<=sqrt(rho_i rho_j)"""
    h=np.pi/2/m; ph=(np.arange(m)+.5)*h; I,J=np.triu_indices(m,1); k=len(I); n=m+k; c=np.r_[-np.full(m,h),np.zeros(k)]
    R1=sp.csc_matrix((np.r_[np.ones(k),np.ones(k),-np.cos(ph[J]-ph[I])],(np.r_[np.arange(k)]*1 if False else np.r_[np.arange(k),np.arange(k),np.arange(k)],np.r_[I,J,m+np.arange(k)])),shape=(k,n)); R2=sp.hstack([sp.identity(m),sp.csc_matrix((m,k))])
    # (rho_i+rho_j, 2w, rho_i-rho_j) in SOC
    r=np.arange(k); A=sp.csc_matrix((np.r_[-np.ones(k),-np.ones(k),-2*np.ones(k),-np.ones(k),np.ones(k)],(np.r_[3*r,3*r,3*r+1,3*r+2,3*r+2],np.r_[I,J,m+r,I,J])),shape=(3*k,n))
    st=clarabel.DefaultSettings(); st.verbose=False; s=clarabel.DefaultSolver(sp.csc_matrix((n,n)),c,sp.vstack([R1,R2,A]).tocsc(),np.r_[np.full(k,.25),np.full(m,.25),np.zeros(3*k)],[clarabel.NonnegativeConeT(k+m)]+[clarabel.SecondOrderConeT(3)]*k,st).solve(); x=np.array(s.x); z=np.array(s.z); return ph,x[:m],-c@x,str(s.status),(I,J,z[:k],z[k:k+m])
if __name__=="__main__":
  for m in (10,20,40):
      ph,rho,v,st,(I,J,z,zd)=solve(m); print(m,'integral of r^2 %.7f -> objective %.7f'%(v,v/4),st); 
  print(np.sqrt(rho).round(4)); print('active pairs',[(int(i),int(j),round(float(w),4)) for i,j,w in zip(I,J,z) if w>1e-5][:60]); print('diag active',(zd>1e-6).sum())
